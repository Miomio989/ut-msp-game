"""
Production 720p (1280x720, 24 fps, 5,784 frames = 241.0 s) Parallel Render Worker
for "Sparkling Spirit" (MBSE AAA CG Music Video).

Usage:
  LP_NUM_THREADS=1 python3 render_production.py <start_frame> <end_frame> <out_mp4>
  (end_frame is exclusive; warms up hair/skirt spring physics & wand trail for 24 frames prior)
"""
import sys, os, time, subprocess
import numpy as np

from xps_model import load_meiko
from engine_gl import SparklingEngine, W, H
from choreography_engine import MeikoAnimator, FPS, N_FRAMES
from mv_director import MVDirector


def render_chunk(f_start, f_end, out_mp4):
    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)
    t0 = time.time()

    rig = load_meiko(force=False)
    au = dict(np.load("/tmp/sparkling_cache/audio_features.npz"))
    anim = MeikoAnimator(rig, au)
    director = MVDirector(anim, au)
    eng = SparklingEngine(W, H)

    # Seamless 24-frame warmup of hair/skirt spring-damper physics & wand ribbon trail!
    w_start = max(0, f_start - 24)
    anim.reset_physics(w_start)
    wand_hist = []
    for wf in range(w_start, f_start):
        pst = anim.evaluate_frame(wf)
        wt = pst["wand_tip"]
        if wt is not None:
            wand_hist.append(wt)
            if len(wand_hist) > 24:
                wand_hist.pop(0)
        else:
            wand_hist.clear()

    # Pipe raw RGB24 frames directly into high-quality H.264 encoder (CRF 20, reasonable size ~25-40MB full MV!)
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264", "-profile:v", "high", "-level", "4.1",
        "-preset", "fast", "-threads", "1", "-crf", "20", "-maxrate", "2200k", "-bufsize", "4400k",
        "-pix_fmt", "yuv420p", "-g", "48", "-bf", "2",
        "-an", out_mp4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    n_tot = f_end - f_start
    t_ren = time.time()
    try:
        for i, f in enumerate(range(f_start, f_end)):
            state = director.build_frame_state(f, wand_history=wand_hist)
            wt = state.get("wand_tip")
            if wt is not None:
                wand_hist.append(wt)
                if len(wand_hist) > 24:
                    wand_hist.pop(0)
            else:
                wand_hist.clear()

            rgb = eng.render_frame(state)
            proc.stdin.write(rgb.tobytes())

            if (i + 1) % 120 == 0 or (i + 1) == n_tot:
                el = time.time() - t_ren
                fps_now = (i + 1) / max(el, 1e-3)
                eta = (n_tot - (i + 1)) / max(fps_now, 1e-3)
                print(f"[{os.path.basename(out_mp4)}] {i+1:4d}/{n_tot} ({(i+1)/n_tot*100:5.1f}%) | {fps_now:.2f} fps | ETA {eta:.0f}s", flush=True)
    finally:
        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg exited with code {ret}")

    sz_mb = os.path.getsize(out_mp4) / (1024 * 1024)
    print(f"[{os.path.basename(out_mp4)}] DONE {n_tot}f in {time.time()-t0:.1f}s -> {sz_mb:.2f} MB", flush=True)


if __name__ == "__main__":
    f0 = int(sys.argv[1])
    f1 = int(sys.argv[2])
    out = sys.argv[3]
    render_chunk(f0, f1, out)
