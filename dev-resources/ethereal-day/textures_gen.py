"""
High-resolution painterly & architectural PBR texture suite generator for
"Ethereal Day" (Mirror's Edge + Dragon Ball + PSO2 cityscape & FF13/14 Pink Crystal Palace).
Produces Diffuse, Normal (Sobel height-derived), Specular/Roughness, Emissive,
volumetric 2D leaf/sakura sprite cards, and a 2048x1024 painterly panoramic sky dome.
"""
import os
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def height_to_normal(h, strength=2.5):
    """Convert 2D float heightfield [0..1] into OpenGL tangent-space normal map uint8 RGB."""
    dx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 0.5 * strength
    dy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * 0.5 * strength
    nx = -dx
    ny = -dy
    nz = np.ones_like(h)
    inv = 1.0 / np.sqrt(nx*nx + ny*ny + nz*nz + 1e-8)
    rgb = np.stack([(nx*inv)*0.5 + 0.5, (ny*inv)*0.5 + 0.5, (nz*inv)*0.5 + 0.5], axis=-1)
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


def fbm_tileable(h, w, octaves=5, seed=42, base_freq=4):
    """Smooth seamless tileable fractal noise via multi-frequency Fourier synthesis."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xx / w * 2.0 * math.pi
    v = yy / h * 2.0 * math.pi
    acc = np.zeros((h, w), dtype=np.float32)
    amp = 0.5
    for o in range(octaves):
        freq = base_freq * (2 ** o)
        # Sum several random wave directions at integer harmonics (guarantees seamless tiling)
        layer = np.zeros((h, w), dtype=np.float32)
        for _ in range(5):
            kx = int(rng.integers(-freq, freq + 1))
            ky = int(rng.integers(-freq, freq + 1))
            if kx == 0 and ky == 0:
                kx = 1
            ph = float(rng.uniform(0, 2 * math.pi))
            layer += np.sin(kx * u + ky * v + ph)
        acc += (layer / 5.0) * amp
        amp *= 0.5
    acc = (acc - acc.min()) / (acc.max() - acc.min() + 1e-8)
    return acc


def gen_plaza_marble(out_dir):
    S = 1024
    n1 = fbm_tileable(S, S, octaves=5, seed=11, base_freq=3)
    n2 = fbm_tileable(S, S, octaves=4, seed=29, base_freq=6)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32) / S

    # Soft veined Carrara pearl marble
    vein = np.abs(np.sin((xx * 3.0 + yy * 2.0 + n1 * 1.45) * math.pi))
    vein = np.power(vein, 0.28)
    vein2 = np.abs(np.sin((xx * 5.0 - yy * 4.0 + n2 * 1.8) * math.pi))
    vein2 = np.power(vein2, 0.35)

    # Base luminous pearl-white with subtle cool ice-blue & blush warmth variation
    r = 0.90 + 0.08 * vein - 0.05 * (1.0 - vein2)
    g = 0.92 + 0.07 * vein - 0.04 * (1.0 - vein2)
    b = 0.96 + 0.04 * vein - 0.02 * (1.0 - vein2)
    diff = np.stack([r, g, b], axis=-1)

    # Geometric beveled 4x4 large luxury marble slabs with champagne-silver inlaid strips
    tile_u = (xx * 4.0) % 1.0
    tile_v = (yy * 4.0) % 1.0
    edge = np.minimum(np.minimum(tile_u, 1.0 - tile_u), np.minimum(tile_v, 1.0 - tile_v))

    height = 0.85 + 0.06 * vein + 0.04 * n2
    # Bevel seam
    groove = np.clip(1.0 - edge / 0.016, 0.0, 1.0)
    height -= groove * 0.45
    diff = diff * (1.0 - 0.16 * groove[..., None])

    # Delicate inlaid silver-cyan trim line slightly inside tile edge
    inlay = np.exp(-((edge - 0.045) / 0.0045) ** 2)
    diff = diff * (1.0 - 0.35 * inlay[..., None]) + np.array([0.74, 0.86, 0.98])[None, None, :] * (0.35 * inlay[..., None])
    height += inlay * 0.06

    # Subtle glowing photonic micro-dots at tile corners
    c_dist = np.sqrt(np.minimum(tile_u, 1.0 - tile_u)**2 + np.minimum(tile_v, 1.0 - tile_v)**2)
    emis_mask = np.exp(-(c_dist / 0.026) ** 2)
    emissive = np.zeros((S, S, 3), dtype=np.float32)
    emissive[..., 0] = 0.30 * emis_mask
    emissive[..., 1] = 0.85 * emis_mask
    emissive[..., 2] = 1.00 * emis_mask

    spec = np.clip(0.72 + 0.18 * vein - 0.5 * groove + 0.2 * inlay, 0.05, 1.0)

    Image.fromarray(np.clip(diff * 255, 0, 255).astype(np.uint8)).save(os.path.join(out_dir, 'plaza_marble_diffuse.png'))
    Image.fromarray(height_to_normal(height, 4.0)).save(os.path.join(out_dir, 'plaza_marble_normal.png'))
    Image.fromarray(np.clip(spec * 255, 0, 255).astype(np.uint8)).save(os.path.join(out_dir, 'plaza_marble_spec.png'))
    Image.fromarray(np.clip(emissive * 255, 0, 255).astype(np.uint8)).save(os.path.join(out_dir, 'plaza_marble_emissive.png'))


def gen_stage_medallion(out_dir):
    """Ornate PSO2 x FF14 x MBSE circular star-crest celestial stage floor medallion."""
    S = 1024
    cx, cy = S / 2.0, S / 2.0
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    dx = (xx - cx) / (S * 0.5)
    dy = (yy - cy) / (S * 0.5)
    rad = np.sqrt(dx*dx + dy*dy)
    ang = np.arctan2(dy, dx)

    n1 = fbm_tileable(S, S, octaves=4, seed=77, base_freq=4)
    vein = np.power(np.abs(np.sin((dx * 2.5 + dy * 1.8 + n1 * 1.3) * math.pi)), 0.3)

    # Pearlescent white-ice marble base transitioning to celestial azure-lavender ring accents
    diff = np.stack([
        0.92 + 0.06 * vein,
        0.94 + 0.05 * vein,
        0.98 + 0.02 * vein,
    ], axis=-1)
    height = 0.80 + 0.05 * vein
    emissive = np.zeros((S, S, 3), dtype=np.float32)

    # Outer & inner concentric gold/silver architectural rings
    for r_ring, width, col, glow_col in [
        (0.94, 0.018, (0.86, 0.80, 0.72), None),
        (0.89, 0.010, (0.55, 0.90, 1.00), (0.35, 0.92, 1.0)),
        (0.76, 0.022, (0.88, 0.76, 0.84), None),
        (0.71, 0.009, (1.00, 0.62, 0.84), (1.0, 0.45, 0.78)),
        (0.50, 0.014, (0.84, 0.88, 0.95), None),
        (0.45, 0.008, (0.48, 0.88, 1.00), (0.32, 0.88, 1.0)),
        (0.22, 0.012, (0.95, 0.84, 0.76), (1.0, 0.65, 0.85)),
    ]:
        ring = np.exp(-((rad - r_ring) / width) ** 2)
        c = np.array(col)[None, None, :]
        diff = diff * (1.0 - 0.75 * ring[..., None]) + c * (0.75 * ring[..., None])
        height += ring * 0.14
        if glow_col is not None:
            gc = np.array(glow_col)[None, None, :]
            emissive += gc * (ring[..., None] * 1.0)

    # 8-pointed celestial compass star & 16 delicate radial astrolabe spokes (high MBSE detail density!)
    star8 = np.cos(ang * 8.0) * 0.5 + 0.5
    petal_env = np.exp(-((rad - (0.34 + 0.10 * star8)) / 0.012) ** 2)
    outer_arc = np.exp(-((rad - (0.82 + 0.045 * np.cos(ang * 16.0))) / 0.007) ** 2)
    spokes = np.power(np.abs(np.cos(ang * 8.0)), 64.0) * ((rad > 0.22) & (rad < 0.89)).astype(np.float32)
    sub_spokes = np.power(np.abs(np.cos(ang * 16.0)), 96.0) * ((rad > 0.50) & (rad < 0.76)).astype(np.float32)

    # Champagne-gold filigree + cyan-pink crystal glow
    gold = np.array([0.92, 0.82, 0.64])[None, None, :]
    cyan = np.array([0.35, 0.90, 1.00])[None, None, :]
    pink = np.array([1.00, 0.55, 0.82])[None, None, :]

    diff = diff * (1.0 - 0.6 * spokes[..., None]) + gold * (0.6 * spokes[..., None])
    diff = diff * (1.0 - 0.5 * sub_spokes[..., None]) + gold * (0.5 * sub_spokes[..., None])
    diff = diff * (1.0 - 0.7 * petal_env[..., None]) + pink * (0.7 * petal_env[..., None])
    diff = diff * (1.0 - 0.6 * outer_arc[..., None]) + cyan * (0.6 * outer_arc[..., None])

    emissive += pink * (petal_env[..., None] * 0.85) + cyan * (outer_arc[..., None] * 0.75) + cyan * (spokes[..., None] * 0.25)
    height += (spokes + sub_spokes) * 0.08 + (petal_env + outer_arc) * 0.12

    # Subtle inlaid geometric band tint between r=0.50..0.71 (soft pearl-sky tint)
    band = ((rad > 0.51) & (rad < 0.70)).astype(np.float32)
    diff = diff * (1.0 - 0.12 * band[..., None]) + np.array([0.78, 0.88, 0.99])[None, None, :] * (0.12 * band[..., None])

    # Crisp vector geometric star accents via PIL overlay
    im_e = Image.fromarray(np.clip(emissive * 255, 0, 255).astype(np.uint8))
    draw_e = ImageDraw.Draw(im_e)
    for k in range(16):
        a = k * (2.0 * math.pi / 16.0)
        x0 = cx + math.cos(a) * (S * 0.305)
        y0 = cy + math.sin(a) * (S * 0.305)
        r_dot = 7 if k % 2 == 0 else 4
        c_dot = (130, 235, 255) if k % 2 == 0 else (255, 160, 220)
        draw_e.ellipse([x0 - r_dot, y0 - r_dot, x0 + r_dot, y0 + r_dot], fill=c_dot)
    im_e = im_e.filter(ImageFilter.GaussianBlur(radius=1.2))

    spec = np.clip(0.82 + 0.15 * (spokes + petal_env), 0.1, 1.0)
    Image.fromarray(np.clip(diff * 255, 0, 255).astype(np.uint8)).save(os.path.join(out_dir, 'stage_medallion_diffuse.png'))
    Image.fromarray(height_to_normal(height, 4.5)).save(os.path.join(out_dir, 'stage_medallion_normal.png'))
    Image.fromarray(np.clip(spec * 255, 0, 255).astype(np.uint8)).save(os.path.join(out_dir, 'stage_medallion_spec.png'))
    im_e.save(os.path.join(out_dir, 'stage_medallion_emissive.png'))


def gen_mirrors_edge_glass(out_dir):
    """Crisp Mirror's Edge sky-reflecting curtain wall glass with mullions, interior floors & cyan/white bands."""
    S = 1024
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32) / S
    cols, rows = 8, 12
    cu = (xx * cols) % 1.0
    cv = (yy * rows) % 1.0
    col_id = np.floor(xx * cols).astype(np.int32)
    row_id = np.floor(yy * rows).astype(np.int32)

    # Subtle per-pane glass tint variation + diagonal sky reflection sheen
    rng = np.random.default_rng(103)
    pane_var = rng.uniform(-0.04, 0.05, (rows, cols))
    pv = pane_var[row_id % rows, col_id % cols]
    diag = np.sin((xx * 1.4 + yy * 0.9) * math.pi) * 0.08

    # Glass color: luminous azure-cyan skyscraper glazing reflecting white clouds
    r = 0.56 + 0.16 * (1.0 - cv) + pv + diag
    g = 0.78 + 0.14 * (1.0 - cv) + pv + diag
    b = 0.94 + 0.06 * (1.0 - cv) + pv * 0.5 + diag * 0.5

    # Horizontal bright white Mirror's Edge architectural floor spandrel bands every 3 floors
    spandrel = (cv < 0.22).astype(np.float32)
    thick_spandrel = ((row_id % 3 == 0) & (cv < 0.34)).astype(np.float32)
    white_band = np.maximum(spandrel, thick_spandrel)

    # Vertical & horizontal crisp aluminum mullions
    mullion_v = ((cu < 0.055) | (cu > 0.945)).astype(np.float32)
    mullion_h = ((cv < 0.06) | (cv > 0.95)).astype(np.float32)
    mullion = np.maximum(mullion_v, mullion_h)

    diff = np.stack([r, g, b], axis=-1)
    # Mix crisp pure white ceramic spandrel & light silver mullions
    diff = diff * (1.0 - white_band[..., None]) + np.array([0.94, 0.96, 0.99])[None, None, :] * white_band[..., None]
    diff = diff * (1.0 - 0.85 * mullion[..., None]) + np.array([0.84, 0.88, 0.94])[None, None, :] * (0.85 * mullion[..., None])

    height = 0.35 + 0.45 * white_band + 0.25 * mullion
    spec = np.clip(0.95 * (1.0 - white_band) + 0.42 * white_band, 0.1, 1.0)

    # Subtle glowing horizontal aqua architectural accent strip on every 6th floor
    accent = ((row_id % 6 == 0) & (cv > 0.28) & (cv < 0.34)).astype(np.float32)
    emissive = np.stack([0.25 * accent, 0.85 * accent, 1.0 * accent], axis=-1)

    Image.fromarray(np.clip(diff * 255, 0, 255).astype(np.uint8)).save(os.path.join(out_dir, 'mirrors_glass_diffuse.png'))
    Image.fromarray(height_to_normal(height, 3.5)).save(os.path.join(out_dir, 'mirrors_glass_normal.png'))
    Image.fromarray(np.clip(spec * 255, 0, 255).astype(np.uint8)).save(os.path.join(out_dir, 'mirrors_glass_spec.png'))
    Image.fromarray(np.clip(emissive * 255, 0, 255).astype(np.uint8)).save(os.path.join(out_dir, 'mirrors_glass_emissive.png'))


def gen_white_ceramic(out_dir):
    """Ultra-clean Mirror's Edge / Dragon Ball white composite panels with subtle panel seams."""
    S = 512
    n = fbm_tileable(S, S, octaves=4, seed=55, base_freq=4)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32) / S
    u = (xx * 4.0) % 1.0
    v = (yy * 4.0) % 1.0
    edge = np.minimum(np.minimum(u, 1.0 - u), np.minimum(v, 1.0 - v))
    groove = np.clip(1.0 - edge / 0.022, 0.0, 1.0)

    base = 0.94 + 0.03 * n - 0.12 * groove
    diff = np.stack([base * 0.99, base * 1.00, np.clip(base * 1.02, 0, 1)], axis=-1)
    height = 0.85 + 0.04 * n - 0.40 * groove
    spec = np.clip(0.55 + 0.10 * n - 0.35 * groove, 0.1, 1.0)

    Image.fromarray(np.clip(diff * 255, 0, 255).astype(np.uint8)).save(os.path.join(out_dir, 'white_ceramic_diffuse.png'))
    Image.fromarray(height_to_normal(height, 3.2)).save(os.path.join(out_dir, 'white_ceramic_normal.png'))
    Image.fromarray(np.clip(spec * 255, 0, 255).astype(np.uint8)).save(os.path.join(out_dir, 'white_ceramic_spec.png'))


def gen_palace_textures(out_dir):
    """FF13/FF14 x Disney Pink Crystal Palace: ornate upright gothic-futurist crystal lancets, pilasters & rose-gold tracery."""
    S = 1024
    n = fbm_tileable(S, S, octaves=5, seed=91, base_freq=4)
    n2 = fbm_tileable(S, S, octaves=4, seed=97, base_freq=8)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32) / S
    # Flip vertical coordinate so v_up=0 is bottom, v_up=1 is top!
    v_up = 1.0 - yy

    vein = np.power(np.abs(np.sin((xx * 4.0 + v_up * 3.0 + n * 1.4) * math.pi)), 0.32)
    # Pearlescent alabaster-blush carved palace stone
    diff = np.stack([
        0.96 + 0.04 * vein - 0.07 * (1.0 - n2),
        0.78 + 0.08 * vein - 0.08 * (1.0 - n2),
        0.86 + 0.06 * vein - 0.06 * (1.0 - n2),
    ], axis=-1)
    height = 0.72 + 0.06 * vein
    emissive = np.zeros((S, S, 3), dtype=np.float32)

    cu = (xx * 6.0) % 1.0
    cv = (v_up * 3.0) % 1.0
    dx = np.abs(cu - 0.5)

    # Upright Gothic pointed lancet arch (peaks gracefully at cv=0.84)
    arch_top = 0.84 - 1.15 * (dx ** 1.55)
    in_win = ((dx < 0.27) & (cv > 0.14) & (cv < arch_top)).astype(np.float32)
    win_frame = ((dx < 0.33) & (cv > 0.11) & (cv < arch_top + 0.055)).astype(np.float32) * (1.0 - in_win)

    # Fluted vertical pilasters between arched bays
    pilaster = ((dx > 0.41)).astype(np.float32)
    flutes = np.sin(cu * math.pi * 24.0) * 0.5 + 0.5
    # Delicate gothic stained-glass mullions & rose-oculus inside window
    mullion_c = ((dx < 0.022) & (in_win > 0.5)).astype(np.float32)
    mullion_h = ((np.abs(cv - 0.45) < 0.018) & (in_win > 0.5)).astype(np.float32)
    oc_r = np.sqrt((cu - 0.5)**2 + ((cv - 0.62) * 0.85)**2)
    oculus_ring = (np.exp(-((oc_r - 0.085) / 0.015) ** 2) * in_win)
    tracery = np.clip(mullion_c + mullion_h + oculus_ring, 0.0, 1.0)

    # Horizontal ornate rose-gold cornices & recessed frieze
    cornice = np.exp(-((cv - 0.05) / 0.028) ** 2) + np.exp(-((cv - 0.94) / 0.028) ** 2)
    frieze = ((cv > 0.07) & (cv < 0.11)).astype(np.float32)

    rose_gold = np.array([0.96, 0.78, 0.62])[None, None, :]
    pearl_trim = np.array([1.00, 0.94, 0.96])[None, None, :]
    # Iridescent FF14 rose-crystal stained glass gradient inside window
    win_grad = np.clip((cv - 0.14) / 0.70, 0.0, 1.0)
    win_glass = np.stack([
        0.82 + 0.18 * win_grad,
        0.34 + 0.42 * win_grad,
        0.74 + 0.24 * (1.0 - win_grad * 0.3),
    ], axis=-1)
    win_glow = np.stack([
        0.95 * (0.45 + 0.55 * win_grad),
        0.52 * (0.35 + 0.65 * win_grad),
        0.88 * (0.55 + 0.45 * win_grad),
    ], axis=-1)

    diff = diff * (1.0 - 0.22 * pilaster[..., None]) + pearl_trim * (0.14 * pilaster[..., None] * (0.6 + 0.4 * flutes[..., None]))
    diff = diff * (1.0 - 0.78 * win_frame[..., None]) + rose_gold * (0.78 * win_frame[..., None])
    diff = diff * (1.0 - 0.65 * cornice[..., None]) + rose_gold * (0.65 * cornice[..., None])
    diff = diff * (1.0 - 0.25 * frieze[..., None])
    diff = diff * (1.0 - in_win[..., None]) + win_glass * in_win[..., None]
    diff = diff * (1.0 - 0.85 * tracery[..., None]) + rose_gold * (0.85 * tracery[..., None])
    emissive += win_glow * (in_win[..., None] * (1.0 - 0.85 * tracery[..., None]) * 0.75)

    height = height + 0.14 * pilaster * flutes - 0.38 * in_win + 0.24 * win_frame + 0.20 * cornice + 0.16 * tracery
    spec = np.clip(0.55 + 0.40 * in_win + 0.28 * (win_frame + cornice + tracery), 0.1, 1.0)

    Image.fromarray(np.clip(diff * 255, 0, 255).astype(np.uint8)).save(os.path.join(out_dir, 'palace_marble_diffuse.png'))
    Image.fromarray(height_to_normal(height, 4.5)).save(os.path.join(out_dir, 'palace_marble_normal.png'))
    Image.fromarray(np.clip(spec * 255, 0, 255).astype(np.uint8)).save(os.path.join(out_dir, 'palace_marble_spec.png'))
    Image.fromarray(np.clip(emissive * 255, 0, 255).astype(np.uint8)).save(os.path.join(out_dir, 'palace_marble_emissive.png'))

    # Pink faceted crystal / enchanted rose spire roof texture (512x512)
    R = 512
    ry, rx = np.mgrid[0:R, 0:R].astype(np.float32) / R
    v_r = 1.0 - ry
    rn = fbm_tileable(R, R, octaves=3, seed=131, base_freq=5)
    su = ((rx * 12.0 + np.floor(v_r * 16.0) * 0.5) % 1.0)
    sv = (v_r * 16.0) % 1.0
    facet = np.abs(su - 0.5) * 1.4 + sv * 0.6
    shingle_h = np.clip(1.0 - facet * 0.5, 0.2, 1.0)
    grad = v_r
    rd = np.stack([
        0.88 + 0.12 * grad + 0.03 * rn,
        0.18 + 0.34 * grad + 0.07 * shingle_h,
        0.54 + 0.28 * grad + 0.05 * shingle_h,
    ], axis=-1)
    rib = np.exp(-((su - 0.5) / 0.045) ** 2) * 0.35
    rd = rd * (1.0 - rib[..., None]) + np.array([1.0, 0.88, 0.68])[None, None, :] * rib[..., None]
    re = np.stack([0.48 * grad * shingle_h, 0.16 * grad * shingle_h, 0.38 * grad * shingle_h], axis=-1)

    Image.fromarray(np.clip(rd * 255, 0, 255).astype(np.uint8)).save(os.path.join(out_dir, 'palace_roof_diffuse.png'))
    Image.fromarray(height_to_normal(shingle_h, 4.5)).save(os.path.join(out_dir, 'palace_roof_normal.png'))
    Image.fromarray(np.clip(re * 255, 0, 255).astype(np.uint8)).save(os.path.join(out_dir, 'palace_roof_emissive.png'))


def gen_tree_and_foliage_sprites(out_dir):
    """Painterly tree bark + hand-crafted layered 2D volumetric sakura blossom & leaf sprite cards."""
    # 1. Bark texture
    S = 512
    n = fbm_tileable(S, S, octaves=5, seed=211, base_freq=6)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32) / S
    ridges = np.sin((xx * 18.0 + n * 2.2) * math.pi) * 0.5 + 0.5
    bark_h = 0.5 * ridges + 0.5 * n
    bark = np.stack([
        0.34 + 0.18 * bark_h,
        0.26 + 0.14 * bark_h,
        0.25 + 0.12 * bark_h,
    ], axis=-1)
    Image.fromarray(np.clip(bark * 255, 0, 255).astype(np.uint8)).save(os.path.join(out_dir, 'tree_bark_diffuse.png'))
    Image.fromarray(height_to_normal(bark_h, 5.0)).save(os.path.join(out_dir, 'tree_bark_normal.png'))

    # 2. Painterly Sakura Blossom Cluster Sprite Card (512x512 RGBA)
    im = Image.new('RGBA', (512, 512), (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)
    rng = np.random.default_rng(307)

    # Fine graceful dark cherry twigs radiating from bottom-center
    for ang_deg, length in [(-42, 230), (-18, 285), (4, 300), (24, 270), (46, 215)]:
        a = math.radians(ang_deg - 90)
        x0, y0 = 256, 465
        x1 = x0 + math.cos(a) * length
        y1 = y0 + math.sin(a) * length
        xm = (x0 + x1) * 0.5 + rng.uniform(-18, 18)
        ym = (y0 + y1) * 0.5 + rng.uniform(-12, 12)
        draw.line([(x0, y0), (xm, ym), (x1, y1)], fill=(96, 66, 68, 245), width=6)

    # Layer 1 (back shadow blossoms), Layer 2 (mid lush blossoms), Layer 3 (bright sunlit foreground blossoms)
    layers = [
        (36, 26, 40, (238, 152, 186), (210, 108, 152)),
        (46, 22, 36, (254, 192, 218), (240, 138, 178)),
        (38, 18, 30, (255, 236, 244), (252, 175, 206)),
    ]
    for count, r_min, r_max, col_tip, col_core in layers:
        for _ in range(count):
            # Organic cluster silhouette
            ang_c = rng.uniform(0, 2 * math.pi)
            dist_c = math.sqrt(rng.uniform(0, 1.0)) * 185.0
            bx = 256 + math.cos(ang_c) * dist_c
            by = 248 + math.sin(ang_c) * dist_c * 0.88
            rad = float(rng.uniform(r_min, r_max))
            rot0 = float(rng.uniform(0, 2 * math.pi))
            # Draw 5 delicate cupped sakura petals
            for p in range(5):
                pa = rot0 + p * (2.0 * math.pi / 5.0)
                px = bx + math.cos(pa) * rad * 0.58
                py = by + math.sin(pa) * rad * 0.58
                # Polygon petal with slight sakura notch
                pts = []
                for k in range(9):
                    t = k / 8.0
                    la = (t - 0.5) * 1.15
                    notch = 0.84 if abs(t - 0.5) < 0.08 else 1.0
                    pr = rad * (0.45 + 0.58 * math.sin(t * math.pi)) * notch
                    pts.append((bx + math.cos(pa + la) * pr, by + math.sin(pa + la) * pr))
                pts.append((bx, by))
                draw.polygon(pts, fill=col_tip + (248,))
            # Rosy center & tiny golden stamens
            cr = rad * 0.24
            draw.ellipse([bx - cr, by - cr, bx + cr, by + cr], fill=col_core + (255,))
            for s in range(5):
                sa = rot0 + s * 1.25 + 0.3
                sx = bx + math.cos(sa) * rad * 0.28
                sy = by + math.sin(sa) * rad * 0.28
                draw.ellipse([sx - 2, sy - 2, sx + 2, sy + 2], fill=(255, 224, 130, 255))

    # Crisp soft painterly polish
    im.save(os.path.join(out_dir, 'sakura_cluster_rgba.png'))

    # 3. Sunlit Emerald-Mint Foliage Cluster Sprite Card (512x512 RGBA)
    im2 = Image.new('RGBA', (512, 512), (0, 0, 0, 0))
    d2 = ImageDraw.Draw(im2)
    for ang_deg, length in [(-45, 220), (-15, 280), (15, 275), (45, 210)]:
        a = math.radians(ang_deg - 90)
        d2.line([(256, 460), (256 + math.cos(a) * length, 460 + math.sin(a) * length)], fill=(72, 92, 64, 240), width=5)

    leaf_layers = [
        (55, 34, 54, (44, 128, 92), (30, 96, 70)),
        (60, 30, 48, (76, 178, 122), (50, 142, 94)),
        (45, 24, 40, (142, 226, 148), (94, 194, 118)),
    ]
    for count, lmin, lmax, c_hi, c_lo in leaf_layers:
        for _ in range(count):
            ang_c = rng.uniform(0, 2 * math.pi)
            dist_c = math.sqrt(rng.uniform(0, 1.0)) * 182.0
            lx = 256 + math.cos(ang_c) * dist_c
            ly = 248 + math.sin(ang_c) * dist_c * 0.88
            ll = float(rng.uniform(lmin, lmax))
            lw = ll * 0.40
            la = float(rng.uniform(0, 2 * math.pi))
            ca, sa = math.cos(la), math.sin(la)
            pts = [
                (lx - ca * ll * 0.5, ly - sa * ll * 0.5),
                (lx - sa * lw, ly + ca * lw),
                (lx + ca * ll * 0.65, ly + sa * ll * 0.65),
                (lx + sa * lw, ly - ca * lw),
            ]
            d2.polygon(pts, fill=c_hi + (248,))
            d2.line([pts[0], pts[2]], fill=c_lo + (220,), width=2)
    im2.save(os.path.join(out_dir, 'foliage_cluster_rgba.png'))

    # 4. Delicate 3D Petal & Sparkle Particle Sprites
    pet = Image.new('RGBA', (128, 128), (0, 0, 0, 0))
    dp = ImageDraw.Draw(pet)
    # Soft gradient sakura petal
    for step in range(20, 0, -1):
        t = step / 20.0
        r_c = 255
        g_c = int(170 + 78 * (1.0 - t))
        b_c = int(206 + 44 * (1.0 - t))
        a_c = int(245)
        rx_s = 38 * t
        ry_s = 54 * t
        dp.ellipse([64 - rx_s, 64 - ry_s, 64 + rx_s, 64 + ry_s], fill=(r_c, g_c, b_c, a_c))
    # Tiny petal tip notch
    dp.polygon([(56, 8), (64, 24), (72, 8)], fill=(0, 0, 0, 0))
    pet = pet.filter(ImageFilter.GaussianBlur(radius=0.8))
    pet.save(os.path.join(out_dir, 'petal_sprite_rgba.png'))

    # 4-point star sparkle sprite
    sy, sx = np.mgrid[0:128, 0:128].astype(np.float32)
    ux = (sx - 64.0) / 64.0
    uy = (sy - 64.0) / 64.0
    rr = np.sqrt(ux*ux + uy*uy)
    core = np.exp(-(rr / 0.22) ** 2)
    ray_x = np.exp(-np.abs(uy) / 0.045) * np.exp(-np.abs(ux) / 0.65)
    ray_y = np.exp(-np.abs(ux) / 0.045) * np.exp(-np.abs(uy) / 0.65)
    sp_a = np.clip(core + 0.75 * (ray_x + ray_y), 0.0, 1.0)
    sp = np.stack([
        np.ones_like(sp_a),
        0.92 + 0.08 * core,
        0.96 + 0.04 * core,
        sp_a,
    ], axis=-1)
    Image.fromarray(np.clip(sp * 255, 0, 255).astype(np.uint8)).save(os.path.join(out_dir, 'sparkle_sprite_rgba.png'))


def gen_sky_panorama(out_dir):
    """2048x1024 painterly East-Asian cinematic daytime sky dome with towering Shinkai/FFXIV cumulus clouds."""
    W, H = 2048, 1024
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u = xx / W
    v = yy / H
    elev = (0.5 - v) * math.pi
    az = u * 2.0 * math.pi

    ce = np.cos(elev)
    dx = ce * np.sin(az)
    dy = np.sin(elev)
    dz = ce * np.cos(az)

    t_up = np.clip(dy, 0.0, 1.0)
    zenith = np.array([0.05, 0.28, 0.84])[None, None, :]
    midsky = np.array([0.20, 0.62, 0.98])[None, None, :]
    horizon = np.array([0.86, 0.95, 1.00])[None, None, :]
    rose_horiz = np.array([1.00, 0.80, 0.91])[None, None, :]
    nadir = np.array([0.55, 0.74, 0.92])[None, None, :]

    sky = np.where(
        dy[..., None] >= 0.0,
        horizon * np.power(1.0 - t_up[..., None], 2.4) +
        midsky * (2.0 * np.power(t_up[..., None], 0.52) * (1.0 - t_up[..., None])) +
        zenith * np.power(t_up[..., None], 0.92),
        horizon * (1.0 - np.clip(-dy[..., None] * 2.5, 0, 1)) + nadir * np.clip(-dy[..., None] * 2.5, 0, 1),
    )

    # Luminous rose-blush horizon halo behind Pink Crystal Palace (+Z)
    palace_glow = np.power(np.clip(dz, 0.0, 1.0), 2.0) * np.exp(-((dy - 0.08) / 0.22) ** 2)
    sky = sky * (1.0 - 0.52 * palace_glow[..., None]) + rose_horiz * (0.52 * palace_glow[..., None])

    # Radiant sun disc & golden-rose corona
    sun_dir = np.array([0.74, 0.54, 0.40], dtype=np.float32)
    sun_dir /= np.linalg.norm(sun_dir)
    sdot = np.clip(dx * sun_dir[0] + dy * sun_dir[1] + dz * sun_dir[2], 0.0, 1.0)
    sun_halo = np.power(sdot, 6.0) * 0.25 + np.power(sdot, 48.0) * 0.45 + np.power(sdot, 420.0) * 1.4
    sky += np.array([1.00, 0.94, 0.85])[None, None, :] * sun_halo[..., None]

    # Sculpted towering Makoto Shinkai / FFXIV cumulus cloud banks around the horizon!
    c1 = fbm_tileable(H // 2, W // 2, octaves=5, seed=409, base_freq=3)
    c2 = fbm_tileable(H // 2, W // 2, octaves=5, seed=521, base_freq=7)
    c3 = fbm_tileable(H // 2, W // 2, octaves=4, seed=613, base_freq=14)
    c1 = np.array(Image.fromarray((c1 * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR), dtype=np.float32) / 255.0
    c2 = np.array(Image.fromarray((c2 * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR), dtype=np.float32) / 255.0
    c3 = np.array(Image.fromarray((c3 * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR), dtype=np.float32) / 255.0

    # Billowing cumulus towers peaking at varying heights across azimuth
    tower_envelope = np.clip(0.36 * np.sin(az * 3.0 + 0.5) + 0.28 * np.cos(az * 5.0 - 1.2) + 0.65, 0.25, 1.0)
    max_cloud_h = 0.14 + 0.34 * tower_envelope * (0.55 + 0.45 * c1)
    # Soft cumulus silhouette with flat-ish sunlit base at dy=0.02 and puffy cauliflower tops
    base_fade = np.clip((dy - 0.01) / 0.045, 0.0, 1.0)
    top_field = (max_cloud_h - dy) * 3.8 + (c2 - 0.45) * 1.45 + (c3 - 0.5) * 0.55
    cloud_alpha = np.clip(top_field * 1.65, 0.0, 0.96) * base_fade * (dy > 0.005).astype(np.float32)

    # Sculpted anime cloud shading: radiant cream-white crests, warm rose-gold sunward rims, serene periwinkle-violet shadows!
    c_height_frac = np.clip((dy - 0.03) / np.maximum(max_cloud_h, 0.08), 0.0, 1.0)
    lit_factor = np.clip(c_height_frac * 0.85 + (c2 - 0.42) * 0.95 + (c3 - 0.48) * 0.45 + sdot * 0.35, 0.0, 1.0)
    lit_factor = np.power(lit_factor, 0.78)
    cloud_deep_shadow = np.array([0.62, 0.72, 0.92])[None, None, :]
    cloud_mid = np.array([0.88, 0.91, 0.98])[None, None, :]
    cloud_crest = np.array([1.00, 0.99, 0.97])[None, None, :]
    cloud_rose = np.array([1.00, 0.87, 0.94])[None, None, :]

    cloud_col = np.where(
        lit_factor[..., None] < 0.5,
        cloud_deep_shadow * (1.0 - lit_factor[..., None] * 2.0) + cloud_mid * (lit_factor[..., None] * 2.0),
        cloud_mid * (1.0 - (lit_factor[..., None] - 0.5) * 2.0) + cloud_crest * ((lit_factor[..., None] - 0.5) * 2.0),
    )
    cloud_col = cloud_col * (1.0 - 0.28 * palace_glow[..., None]) + cloud_rose * (0.28 * palace_glow[..., None])
    # Sunlit silver-gold rim lining near sun
    cloud_col += np.array([0.28, 0.22, 0.16])[None, None, :] * (np.power(sdot, 5.0) * (1.0 - cloud_alpha * 0.5))[..., None]

    sky = sky * (1.0 - cloud_alpha[..., None]) + np.clip(cloud_col, 0.0, 1.3) * cloud_alpha[..., None]

    # Delicate sweeping high-altitude cirrus ribbons
    cirrus_wave = np.sin(az * 2.0 + dy * 14.0 + c1 * 4.0) * 0.5 + 0.5
    cirrus = np.clip((c2 * 0.6 + c3 * 0.4) * cirrus_wave - 0.36, 0.0, 1.0) * np.exp(-((dy - 0.52) / 0.22) ** 2) * 0.55
    sky = sky * (1.0 - cirrus[..., None]) + np.array([0.99, 0.98, 1.0])[None, None, :] * cirrus[..., None]

    Image.fromarray(np.clip(sky * 255, 0, 255).astype(np.uint8)).save(os.path.join(out_dir, 'sky_panorama.png'))


def generate_all(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    print("Generating plaza marble...")
    gen_plaza_marble(out_dir)
    print("Generating ornate celestial stage medallion...")
    gen_stage_medallion(out_dir)
    print("Generating Mirror's Edge glass curtain wall...")
    gen_mirrors_edge_glass(out_dir)
    print("Generating clean white ceramic panels...")
    gen_white_ceramic(out_dir)
    print("Generating FF13/14 Pink Crystal Palace textures...")
    gen_palace_textures(out_dir)
    print("Generating painterly bark, sakura & emerald volumetric foliage cards...")
    gen_tree_and_foliage_sprites(out_dir)
    print("Generating painterly 2048x1024 sky panorama...")
    gen_sky_panorama(out_dir)
    print("All textures generated in", out_dir)


if __name__ == '__main__':
    tex_dir = '/tmp/workspace/ut-msp-game/dev-resources/ethereal-day/textures'
    generate_all(tex_dir)
