"""Milestone 2 visual audit: renders Meiko close-up + 6 estate zones at 1280x720 and times render speed."""
import math, os, time
import numpy as np
from PIL import Image
from xps_loader import parse_meiko
from world_builder import build_world
from renderer import DarkSerenityRenderer, mat4_trs, rot_y_mat3
from estate_map import BENCH_POS, DOORS_Z, DINING_TABLE_POS

OUT_DIR = "/tmp/ut-msp-game/visual-preview/dark-serenity"
os.makedirs(OUT_DIR, exist_ok=True)

world = build_world(force=False)
meiko = parse_meiko(force=False)
ren = DarkSerenityRenderer(world, meiko, 1280, 720)
ident_bones = np.broadcast_to(np.eye(4, dtype=np.float32), (214, 4, 4)).copy()

shots = [
    ("01_meiko_closeup_check.jpg", dict(
        t=60.0, cam_pos=(0.95, 1.85, 8.35), cam_target=(0.0, 1.55, 6.2), fov=36.0,
        meiko_model=mat4_trs((0.0, 0.0, 6.2)), focus_pos=(0.0, 1.3, 6.2),
        title_alpha=0.0, door_open=0.0, curtain_open=0.0,
    )),
    ("02_riverbank_oaks_title.jpg", dict(
        t=6.0, cam_pos=(4.5, 4.2, 56.0), cam_target=(0.0, 6.5, 15.0), fov=52.0,
        meiko_model=mat4_trs((0.0, 0.0, 44.0), rot_y_mat3(math.pi)), focus_pos=(0.0, 1.4, 44.0),
        title_alpha=1.0, door_open=0.0, curtain_open=0.0,
    )),
    ("03_courtyard_fountain_palace.jpg", dict(
        t=72.0, cam_pos=(-12.5, 4.5, 16.0), cam_target=(0.0, 9.5, -16.0), fov=54.0,
        meiko_model=mat4_trs((3.8, 0.0, 6.5)), focus_pos=(3.8, 1.2, 6.5),
        title_alpha=0.0, door_open=0.0, curtain_open=0.0,
    )),
    ("04_grand_foyer_doors.jpg", dict(
        t=92.0, cam_pos=(-4.5, 4.2, -16.5), cam_target=(0.0, 4.5, -34.0), fov=54.0,
        meiko_model=mat4_trs((0.0, 1.6, -21.0), rot_y_mat3(math.pi)), focus_pos=(0.0, 3.0, -21.0),
        title_alpha=0.0, door_open=0.85, curtain_open=0.0,
    )),
    ("05_dining_hall_banquet.jpg", dict(
        t=115.0, cam_pos=(-17.5, 4.5, -21.0), cam_target=(-26.0, 2.9, -30.5), fov=50.0,
        meiko_model=mat4_trs((-23.2, 1.6, -28.0), rot_y_mat3(-math.pi * 0.5)), focus_pos=(-23.2, 2.8, -28.0),
        title_alpha=0.0, door_open=0.8, curtain_open=0.0,
    )),
    ("06_mezzanine_curtains_sunset.jpg", dict(
        t=150.0, cam_pos=(13.0, 9.8, -26.5), cam_target=(22.0, 10.2, -22.2), fov=48.0,
        meiko_model=mat4_trs((19.0, 7.6, -22.5), rot_y_mat3(math.pi * 0.5)), focus_pos=(19.0, 9.0, -22.5),
        title_alpha=0.0, door_open=0.5, curtain_open=0.85,
    )),
    ("07_rooftop_sunset_vista.jpg", dict(
        t=215.0, cam_pos=(-8.5, 21.8, -37.0), cam_target=(18.0, 16.5, 10.0), fov=54.0,
        meiko_model=mat4_trs((0.0, 18.5, -26.0)), focus_pos=(0.0, 19.8, -26.0),
        title_alpha=0.0, door_open=0.0, curtain_open=0.8,
        vfx_runes=[((0.0, 18.56, -26.0), 3.2, 0.5, 0.0, (1.5, 1.1, 0.7, 0.95))],
    )),
]

t0 = time.time()
for fname, st in shots:
    st["bone_mats"] = ident_bones
    img = ren.render_frame(st)
    Image.fromarray(img).save(os.path.join(OUT_DIR, fname), quality=92)
dt = time.time() - t0
print(f"Rendered {len(shots)} 1280x720 HDR frames in {dt:.2f}s ({dt/len(shots)*1000:.1f} ms/frame)")
