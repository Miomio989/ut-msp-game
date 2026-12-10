"""
Pre-bakes choreography physics cleanly and renders a 24-shot full-journey storyboard
contact sheet (covering all 8 estate zones, all 8 prop interactions, singing close-ups,
magic VFX, and sunset progression) for critical visual inspection!
"""
import os, time
import numpy as np
from PIL import Image, ImageDraw
from xps_loader import parse_meiko
from world_builder import build_world
from renderer import DarkSerenityRenderer
from choreography import ChoreographyEngine
from director import get_camera

OUT_DIR = "/tmp/ut-msp-game/visual-preview/dark-serenity"
os.makedirs(OUT_DIR, exist_ok=True)

audio = np.load("/tmp/work/cache/audio_sync.npz")
meiko = parse_meiko(force=False)
world = build_world(force=False)
choreo = ChoreographyEngine(meiko, audio)
ren = DarkSerenityRenderer(world, meiko, 1280, 720)

# 24 key moments covering EVERY zone, EVERY prop interaction, lip-sync close-ups, and sunset arc!
AUDIT_TIMES = [
    (5.0,   "0:05 Title & Ancient Oaks"),
    (12.2,  "0:12 Rose Close-Up Singing"),
    (29.0,  "0:29 Gothic Bridge Walk"),
    (38.0,  "0:38 Bridge Rose Dance"),
    (49.5,  "0:49 Courtyard Fountain"),
    (59.8,  "1:00 Paper Fan Singing CU"),
    (65.5,  "1:05 Courtyard Fan Orbit"),
    (77.5,  "1:17 Sitting Stone Bench"),
    (81.2,  "1:21 Bench Singing CU"),
    (93.4,  "1:33 Pushing Grand Doors"),
    (98.5,  "1:38 Baroque Grand Foyer"),
    (107.8, "1:48 Banquet Dining Hall"),
    (111.8, "1:52 Candles Face Glow"),
    (116.2, "1:56 Pouring Wine Bottle+Glass"),
    (120.4, "2:00 Wine Glass Toast CU"),
    (126.5, "2:06 Dining Hall Chorus 2"),
    (145.5, "2:25 Opening Velvet Curtains"),
    (150.8, "2:31 Sunset God-Rays Singing CU"),
    (168.5, "2:48 Balcony Wand Summoning"),
    (174.0, "2:54 Magic Wand Rune+Ribbon VFX"),
    (193.0, "3:13 Rooftop Spire Sunset"),
    (203.5, "3:23 Finale Singing CU Sparks"),
    (223.0, "3:43 Sunset Horizon Climax"),
    (235.5, "3:55 Illuminated Palace Twilight"),
]
target_frames = {int(round(t * 24)): label for t, label in AUDIT_TIMES}

# Run sequential physics warmup only around each sample (12 frames warmup -> accurate spring & wand trails!)
tiles = []
t0 = time.time()
for ts, label in AUDIT_TIMES:
    f_tgt = int(round(ts * 24))
    choreo.reset_physics()
    for f in range(max(0, f_tgt - 18), f_tgt + 1):
        st = choreo.compute_frame(f)
    cam_pos, cam_target, fov = get_camera(st)
    st["cam_pos"] = cam_pos
    st["cam_target"] = cam_target
    st["fov"] = fov
    img = ren.render_frame(st)
    # Save select hero full-res 720p previews too!
    if ts in (12.2, 59.8, 77.5, 93.4, 116.2, 145.5, 174.0, 223.0):
        slug = label.lower().replace(":", "").replace(" ", "_").replace("+", "_")
        Image.fromarray(img).save(os.path.join(OUT_DIR, f"hero_{slug}.jpg"), quality=92)
    thumb = Image.fromarray(img).resize((426, 240), Image.Resampling.LANCZOS)
    dr = ImageDraw.Draw(thumb)
    dr.rectangle([4, 4, 290, 24], fill=(12, 10, 18))
    dr.text((10, 8), label, fill=(248, 220, 148))
    tiles.append(thumb)

# Assemble 4x6 high-res storyboard contact sheet!
sheet = Image.new("RGB", (426 * 4 + 12, 240 * 6 + 18), (12, 10, 18))
for i, th in enumerate(tiles):
    c, r = i % 4, i // 4
    sheet.paste(th, (c * 429 + 2, r * 243 + 2))
sheet_path = os.path.join(OUT_DIR, "storyboard_24shot_contact_sheet.jpg")
sheet.save(sheet_path, quality=92)
print(f"Rendered 24-shot storyboard contact sheet in {time.time() - t0:.1f}s -> {sheet_path}")
