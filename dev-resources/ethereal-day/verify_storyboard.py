"""Render 9 key storyboard frames across the 4:01 music video to inspect choreography, lip-sync, winking, stairs & camera."""
import os
import time
import numpy as np
from PIL import Image

from audio_sync import analyze_track
from renderer import EtherealRenderer
from choreography import ChoreographyEngine
from director import eval_camera


def main():
    sync = analyze_track()
    fps = int(sync['fps'])
    r = EtherealRenderer(1280, 720, msaa=0, shadow_size=1024)
    choreo = ChoreographyEngine(r.model, sync)

    # 9 critical moments spanning the entire 4:01 timeline!
    sample_times = [
        (  4.5, '01_intro_title'),
        ( 15.8, '02_skywalk_stride'),
        ( 26.2, '03_verse1_sing_closeup'),
        ( 36.8, '04_prechorus_wink_closeup'),
        ( 58.6, '05_chorus1_spin_physics'),
        ( 97.5, '06_crystal_garden_sakura'),
        (153.5, '07_marble_stairs_ascent'),
        (221.0, '08_final_climax_palace'),
        (235.5, '09_outro_hero_pose'),
    ]

    imgs = []
    t_bench = []
    for t_sec, label in sample_times:
        target_f = min(int(sync['n_frames']) - 1, int(round(t_sec * fps)))
        # Warm up spring physics cleanly over preceding 24 frames (1 sec)
        choreo.prev_char_pos = None
        start_f = max(0, target_f - 24)
        for fi in range(start_f, target_f + 1):
            ti = float(sync['times'][fi])
            bp = float(sync['beat_pulse'][fi])
            eye, tgt, fov, ta, fade = eval_camera(ti, bp)
            skin_mats, cpos, _, blush = choreo.step_frame(fi, eye)

        t0 = time.time()
        rgb = r.render_frame(
            eye, tgt, fov, skin_mats, cpos,
            time_sec=float(sync['times'][target_f]),
            beat_pulse=float(sync['beat_pulse'][target_f]),
            energy=float(sync['energy'][target_f]),
            blush_alpha=blush,
            title_alpha=ta,
            fade=fade,
        )
        dt = time.time() - t0
        t_bench.append(dt)
        out_p = f'.inspect/sb_{label}.jpg'
        Image.fromarray(rgb).save(out_p, quality=90)
        imgs.append(out_p)
        print(f"  {label:28s} (t={t_sec:5.1f}s, mouth={sync['mouth_open'][target_f]:.2f}): {dt*1000:.1f} ms")

    print(f"Avg warm FXAA 720p frame time (frames 2..9): {np.mean(t_bench[1:])*1000:.1f} ms")
    # Build 3x3 storyboard contact sheet + keep close-ups high-res for careful face inspection
    import subprocess
    subprocess.run(['montage'] + imgs + ['-tile', '3x3', '-geometry', '640x360+6+6', '-background', '#101624', '-quality', '92', '.inspect/storyboard_9panel.jpg'], check=True)
    # Also save storyboard preview into repo visual-preview/!
    subprocess.run(['cp', '.inspect/storyboard_9panel.jpg', '/tmp/workspace/ut-msp-game/visual-preview/05_storyboard_keyframes_overview.jpg'], check=True)
    print("Saved .inspect/storyboard_9panel.jpg")


if __name__ == '__main__':
    main()
