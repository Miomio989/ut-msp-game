"""
Milestone 2 Verification Script:
1. Renders a 12-view architectural & atmosphere audit across ALL 8 palace zones + sunset progression.
2. Renders a 6-panel close-up inspection of Meiko's PBR face/eyes/outfit shading + all 5 sculpted Hero Props.
"""
import os, time, math
import numpy as np
from PIL import Image, ImageDraw
from engine_gl import SparklingEngine, mat4_trs
from estate_layout import BENCH_POS, FOUNTAIN_POS, DINING_TABLE_E, WINE_SPOT

PREVIEW_DIR = "/tmp/ut-msp-game/visual-preview/sparkling-spirit-gemini"
os.makedirs(PREVIEW_DIR, exist_ok=True)


def run():
    t0 = time.time()
    eng = SparklingEngine()
    print(f"Engine initialized in {time.time() - t0:.2f}s")
    ident_bones = np.tile(np.eye(4, dtype=np.float32), (214, 1, 1))

    # 1. 12-View Architectural Estate Overview across all 8 zones + sunset progression
    views = [
        ("01. Title & Oak Riverbank Vista",      (4.5, 3.6, -84.0),  (0.0, 14.0, 44.0),  0.08, 0.0, 0.0, 0.0, 1.0, []),
        ("02. Carved Stone Bench & Oaks",        (1.8, 1.9, -64.5),  (-3.6, 1.0, -68.2), 0.10, 0.0, 0.0, 0.0, 0.0, [(-5.4, 3.9, -60.0, 12, 1.0,0.78,0.45, 2.2)]),
        ("03. Gothic Viaduct Bridge & Braziers", (3.2, 4.2, -52.0),  (0.0, 10.0, 18.0),  0.18, 0.0, 0.0, 0.0, 0.0, [(-4.2, 3.0, -36.0, 12, 1.0,0.62,0.28, 3.0), (4.2, 3.0, -36.0, 12, 1.0,0.62,0.28, 3.0)]),
        ("04. Courtyard 3-Tier Fountain Plaza",  (-11.5, 7.2, -9.0), (0.0, 9.5, 38.0),   0.26, 0.0, 0.0, 0.0, 0.0, [(-8.5, 7.5, 4.0, 16, 1.0,0.8,0.48, 2.5), (8.5, 7.5, 4.0, 16, 1.0,0.8,0.48, 2.5)]),
        ("05. Colossal Palace & Rose Window",    (0.0, 8.8, 13.5),   (0.0, 26.0, 44.0),  0.34, 0.0, 0.0, 0.0, 0.0, [(-6.6, 8.0, 42.5, 14, 1.0,0.65,0.3, 3.2), (6.6, 8.0, 42.5, 14, 1.0,0.65,0.3, 3.2)]),
        ("06. Monumental Double Doors Opening",  (-3.2, 8.2, 38.5),  (0.0, 9.2, 46.5),   0.42, 0.25, 0.72, 0.0, 0.0, [(0.0, 15.0, 54.0, 22, 1.0,0.78,0.46, 3.8)]),
        ("07. Baroque Grand Foyer & Chandeliers",(2.8, 9.2, 47.0),   (0.0, 9.5, 80.0),   0.48, 0.95, 0.75, 0.0, 0.0, [(0.0, 15.2, 54.0, 22, 1.0,0.78,0.44, 4.2), (0.0, 15.2, 71.0, 22, 1.0,0.78,0.44, 4.2)]),
        ("08. Candlelit Grand Banquet Hall",     (-1.8, 8.6, 68.0),  (3.2, 7.6, 84.0),   0.56, 0.95, 0.0, 0.0, 0.0, [(5.2, 7.6, 80.5, 12, 1.0,0.72,0.35, 3.8), (0.0, 15.2, 83.0, 24, 1.0,0.76,0.42, 4.0), (-5.6, 7.6, 80.5, 12, 1.0,0.72,0.35, 3.2)]),
        ("09. Velvet Curtains Sunset Gallery",   (-2.2, 11.8, 106.5),(0.0, 12.6, 118.0), 0.68, 0.75, 0.0, 0.65, 0.0, [(0.0, 16.0, 109.0, 18, 1.0,0.78,0.46, 3.0), (0.0, 14.0, 117.5, 22, 1.0,0.68,0.35, 4.0)]),
        ("10. Grand Overlook Balcony & Sunset",  ( 2.5, 12.2, 118.5),(2.0, 13.0, 165.0), 0.78, 0.0, 0.0, 1.0, 0.0, [(-9.5, 11.5, 129.4, 14, 1.0,0.65,0.28, 3.2), (9.5, 11.5, 129.4, 14, 1.0,0.65,0.28, 3.2)]),
        ("11. Palace Rooftop Spire Parapet",     (-6.5, 18.2, 138.0),(1.0, 18.5, 165.0), 0.92, 0.0, 0.0, 1.0, 0.0, [(-5.2, 17.0, 155.2, 14, 1.0,0.58,0.25, 3.5), (5.2, 17.0, 155.2, 14, 1.0,0.58,0.25, 3.5)]),
        ("12. Distant Aqueduct & Citadels Vista",(12.0, 24.0, 148.0),(-92.0, 18.0, 20.0),0.96, 0.0, 0.0, 1.0, 0.0, []),
    ]

    tw, th = 426, 240
    sheet = Image.new("RGB", (tw * 3, th * 4), (10, 10, 16))
    draw = ImageDraw.Draw(sheet)
    t_r0 = time.time()
    for i, (lbl, cpos, ctgt, st, ind, dop, cop, ta, pls) in enumerate(views):
        img = eng.render_frame({
            "cam_pos": cpos, "cam_target": ctgt, "fov": 46.0, "time": i * 3.0,
            "sunset_t": st, "indoor": ind, "door_open": dop, "curtain_open": cop,
            "title_alpha": ta, "point_lights": pls, "show_meiko": False,
        })
        im = Image.fromarray(img).resize((tw, th), Image.Resampling.LANCZOS)
        r, c = divmod(i, 3)
        sheet.paste(im, (c * tw, r * th))
        draw.rectangle([c * tw, r * th, c * tw + 275, r * th + 20], fill=(10, 10, 18))
        draw.text((c * tw + 6, r * th + 4), lbl, fill=(245, 224, 172))
    dt = (time.time() - t_r0) / len(views)
    print(f"Rendered 12 estate views @ 720p in {dt*1000:.1f} ms/frame ({1/dt:.2f} fps)")
    sheet.save(os.path.join(PREVIEW_DIR, "01_estate_8zones_overview.jpg"), quality=90)
    sheet.save(".inspect_tmp/01_estate_8zones_overview.jpg", quality=90)

    # 2. 6-Panel Close-Up Audit: Meiko PBR Shading + All Sculpted Hero Props!
    # Place Meiko cleanly at Courtyard (0, 3.0, 18.0) facing -Z toward camera
    m_meiko_root = mat4_trs((0.0, 3.0, 18.0), (0.0, math.pi, 0.0))
    meiko_bones = np.tile(m_meiko_root, (214, 1, 1))
    # Display props on a dark courtyard pedestal at (0, 3.0, 15.0)
    p_base = (0.0, 4.0, 14.0)
    prop_shots = [
        ("A. Meiko Face & Eyes PBR Lighting", (0.28, 4.48, 17.15), (0.0, 4.46, 18.0), True,  {}),
        ("B. Meiko Full Costume (Sunset Rim)",(0.95, 4.05, 15.25), (0.0, 3.92, 18.0), True,  {}),
        ("C. Hero 32-Petal Sculpted Rose",    (0.20, 4.38, 13.56), (0.0, 4.18, 14.0), False, {
            "rose_petals": mat4_trs(p_base, (0.25, 0.5, -0.15)),
            "rose_stem":   mat4_trs(p_base, (0.25, 0.5, -0.15)),
        }),
        ("D. Hero 18-Pleat Ornate Paper Fan", (0.12, 4.22, 13.38), (0.0, 4.18, 14.0), False, {
            "fan_leaf": mat4_trs(p_base, (0.12, 0.25, 0.0)),
            "fan_ribs": mat4_trs(p_base, (0.12, 0.25, 0.0)),
        }),
        ("E. Hero Crystal Magic Wand",        (0.32, 4.44, 13.22), (0.0, 4.34, 14.0), False, {
            "wand_shaft":   mat4_trs(p_base, (0.10, 0.35, -0.22)),
            "wand_crystal": mat4_trs(p_base, (0.10, 0.35, -0.22)),
        }),
        ("F. Hero Wine Bottle, Glass & Pour", (0.34, 4.22, 13.42), (0.04, 4.14, 14.0), False, {
            "wine_bottle": mat4_trs((-0.24, 4.25, 14.0), (0.0, 0.0, -1.25)),
            "wine_glass":  mat4_trs(( 0.16, 3.96, 14.0), (0.0, 0.0, 0.0)),
            "wine_liquid": mat4_trs(( 0.16, 3.96, 14.0), (0.0, 0.0, 0.0)),
            "wine_pour":   mat4_trs(( 0.03, 4.34, 14.0), (0.0, 0.0, 0.0)),
        }),
    ]
    pw, ph = 640, 360
    psheet = Image.new("RGB", (pw * 3, ph * 2), (10, 10, 16))
    pdraw = ImageDraw.Draw(psheet)
    for i, (lbl, cpos, ctgt, sm, pmap) in enumerate(prop_shots):
        img = eng.render_frame({
            "cam_pos": cpos, "cam_target": ctgt, "fov": 38.0, "time": 2.0,
            "sunset_t": 0.45, "indoor": 0.0, "bone_mats": meiko_bones,
            "show_meiko": sm, "props_active": pmap,
            "point_lights": [
                (0.8, 4.8, 13.2, 8.0, 1.0, 0.88, 0.72, 2.2),
                (-0.9, 4.5, 16.5, 9.0, 0.65, 0.80, 1.0, 1.6),
            ],
            "shadow_center": ctgt,
        })
        im = Image.fromarray(img).resize((pw, ph), Image.Resampling.LANCZOS)
        r, c = divmod(i, 3)
        psheet.paste(im, (c * pw, r * ph))
        pdraw.rectangle([c * pw, r * ph, c * pw + 340, r * ph + 24], fill=(10, 10, 18))
        pdraw.text((c * pw + 8, r * ph + 6), lbl, fill=(245, 224, 172))
    psheet.save(os.path.join(PREVIEW_DIR, "02_meiko_and_hero_props_closeup.jpg"), quality=92)
    psheet.save(".inspect_tmp/02_meiko_and_hero_props_closeup.jpg", quality=92)
    print("Saved Milestone 2 verification sheets!")


if __name__ == "__main__":
    run()
