"""
Milestone 3 Visual Director Audit:
- Renders a 36-shot full-timeline contact sheet (covering 0:00 -> 4:01, every ~6.7s + every key beat!)
- Renders 8 full-resolution 1280x720 Hero Keyframe previews inspecting every single prop interaction,
  vocal singing close-up, door opening, wine pour, curtain reveal, wand VFX & rooftop sunset climax!
"""
import os, time
import numpy as np
from PIL import Image, ImageDraw
from xps_model import load_meiko
from engine_gl import SparklingEngine
from choreography_engine import MeikoAnimator, FPS
from mv_director import MVDirector

PREVIEW_DIR = "/tmp/ut-msp-game/visual-preview/sparkling-spirit-gemini"
os.makedirs(PREVIEW_DIR, exist_ok=True)


def run_audit():
    rig = load_meiko()
    au = dict(np.load("/tmp/sparkling_cache/audio_features.npz"))
    anim = MeikoAnimator(rig, au)
    director = MVDirector(anim, au)
    eng = SparklingEngine()

    # 36 curated audit timestamps spanning ALL 40 shots & ALL 8 zones!
    shots_36 = [
        (4.5,   "0:04 Title & Oaks Vista"),
        (11.5,  "0:11 Bench Sitting & Rose"),
        (16.8,  "0:16 Rose Singing CU"),
        (21.2,  "0:21 Bench & Oaks Profile"),
        (26.0,  "0:26 Rising from Bench"),
        (31.5,  "0:31 Viaduct Bridge Walk"),
        (38.0,  "0:38 Bridge Rose Dance"),
        (43.2,  "0:43 Bridge Singing CU"),
        (48.0,  "0:48 River Gorge Crane"),
        (53.0,  "0:53 Courtyard Fountain Reveal"),
        (59.5,  "0:59 Fountain Fan Chorus"),
        (65.0,  "1:05 Paper Fan Singing CU"),
        (70.5,  "1:10 Carpet Fan Dance"),
        (76.0,  "1:16 Carpet Front Singing"),
        (82.5,  "1:22 Grand Stairs Ascent"),
        (90.0,  "1:30 Pushing Double Doors"),
        (96.5,  "1:36 Baroque Grand Foyer"),
        (102.0, "1:42 Foyer Singing CU"),
        (107.0, "1:47 Banquet Hall Reveal"),
        (111.5, "1:51 Candlelight Vocal CU"),
        (116.5, "1:56 Pouring Wine Bottle+Glass"),
        (121.5, "2:01 Wine Glass Toast CU"),
        (127.5, "2:07 Banquet Chorus 2"),
        (132.5, "2:12 Dining Hall Low Angle"),
        (137.5, "2:17 Rear Marble Stairs"),
        (144.2, "2:24 Opening Velvet Curtains"),
        (150.5, "2:30 Sunset God-Rays Singing CU"),
        (156.5, "2:36 Backlit Curtain Silhouette"),
        (164.0, "2:44 Balcony Panorama & Wand"),
        (171.0, "2:51 Balcony Wand Rune Drop"),
        (177.5, "2:57 Wand Ribbons & Halo VFX"),
        (183.5, "3:03 Balcony Singing CU Sparks"),
        (190.5, "3:10 Balcony Crane & Citadels"),
        (208.0, "3:28 Rooftop Spire Orbit"),
        (221.0, "3:41 Sunset Horizon Climax"),
        (237.5, "3:57 Sunset Twilight Outro"),
    ]

    # 8 full-res 720p Hero Keyframes to save individually for ultra-close inspection
    hero_secs = {
        4.5:   "hero_01_title_oaks_vista.jpg",
        16.8:  "hero_02_bench_rose_singing_cu.jpg",
        65.0:  "hero_03_courtyard_paper_fan_cu.jpg",
        90.0:  "hero_04_pushing_grand_doors.jpg",
        116.5: "hero_05_pouring_wine_bottle_glass.jpg",
        144.2: "hero_06_opening_velvet_curtains.jpg",
        177.5: "hero_07_wand_magic_runes_ribbons.jpg",
        221.0: "hero_08_rooftop_sunset_climax.jpg",
    }

    tw, th = 320, 180
    sheet = Image.new("RGB", (tw * 6, th * 6), (10, 10, 16))
    draw = ImageDraw.Draw(sheet)

    t0 = time.time()
    for i, (sec, lbl) in enumerate(shots_36):
        f_idx = int(round(sec * FPS))
        # Warm up spring-damper physics & wand trail for 18 frames before target frame!
        anim.reset_physics(max(0, f_idx - 18))
        w_hist = []
        for pf in range(max(0, f_idx - 18), f_idx):
            pst = anim.evaluate_frame(pf)
            if pst["wand_tip"] is not None:
                w_hist.append(pst["wand_tip"])
        state = director.build_frame_state(f_idx, wand_history=w_hist)
        img = eng.render_frame(state)
        im_full = Image.fromarray(img)

        if sec in hero_secs:
            fn = hero_secs[sec]
            im_full.save(os.path.join(PREVIEW_DIR, fn), quality=92)
            im_full.save(os.path.join(".inspect_tmp", fn), quality=92)

        im_sm = im_full.resize((tw, th), Image.Resampling.LANCZOS)
        r, c = divmod(i, 6)
        sheet.paste(im_sm, (c * tw, r * th))
        draw.rectangle([c * tw, r * th, c * tw + 220, r * th + 18], fill=(10, 10, 18))
        draw.text((c * tw + 5, r * th + 3), lbl, fill=(246, 224, 170))

    dt = time.time() - t0
    sheet.save(os.path.join(PREVIEW_DIR, "03_storyboard_36shots_audit.jpg"), quality=90)
    sheet.save(".inspect_tmp/03_storyboard_36shots_audit.jpg", quality=90)
    print(f"Rendered 36-shot audit + 8 full-res 720p heroes in {dt:.1f}s ({dt/36*1000:.0f} ms/frame)")


if __name__ == "__main__":
    run_audit()
