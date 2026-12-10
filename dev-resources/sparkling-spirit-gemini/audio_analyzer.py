"""
High-precision audio, beat, HPSS harmonic vocal, and formant viseme analyzer for "Sparkling Spirit".
Analyzes nostalogic.mp4 (241.0s, 140.0 BPM) at 24 fps (5,784 frames) to drive:
- Beat-locked choreography (kick impulses, 140 BPM exact grid, phrase bars)
- Expressive vocal lip-sync across BOTH verses and lush stereo-layered choruses
  using Harmonic-Percussive Source Separation (HPSS) + F1/F2 vocal formant tracking
- High-frequency sparkle & bass envelopes for VFX reactivity
"""
import os, json
import numpy as np
from scipy.io import wavfile
from scipy.signal import stft
from scipy.ndimage import median_filter

FPS = 24
DURATION = 241.0
N_FRAMES = int(round(DURATION * FPS))  # 5784

STEREO_WAV = "/tmp/sparkling_cache/track_stereo.wav"
OUT_NPZ = "/tmp/sparkling_cache/audio_features.npz"
OUT_JSON = "/tmp/sparkling_cache/audio_summary.json"


def smooth_env(arr, win=3):
    if win <= 1:
        return arr
    k = np.hanning(win + 2)[1:-1]
    k /= k.sum()
    return np.convolve(arr, k, mode="same")


def analyze():
    sr, data = wavfile.read(STEREO_WAV)
    if data.dtype == np.int16:
        data = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        data = data.astype(np.float32) / 2147483648.0
    L, R = (data[:, 0], data[:, 1]) if data.ndim == 2 else (data, data)

    nperseg = 2048
    hop = 512
    f_stft, t_stft, Z_l = stft(L, fs=sr, nperseg=nperseg, noverlap=nperseg - hop)
    _, _, Z_r = stft(R, fs=sr, nperseg=nperseg, noverlap=nperseg - hop)

    mag_mid = 0.5 * np.abs(Z_l + Z_r)
    mag_side = 0.5 * np.abs(Z_l - Z_r)

    # Harmonic-Percussive Source Separation (HPSS) via 2D median filters
    # Harmonic components are smooth in time (axis=1); percussive are smooth in frequency (axis=0)
    H_med = median_filter(mag_mid, size=(1, 17))
    P_med = median_filter(mag_mid, size=(17, 1))
    H_mask = (H_med ** 2) / (H_med ** 2 + P_med ** 2 + 1e-10)
    P_mask = 1.0 - H_mask
    mag_harm = mag_mid * H_mask
    mag_perc = mag_mid * P_mask

    # Gentle center weighting (preserves stereo-doubled chorus vocals while favoring lead vocal)
    center_w = np.clip(mag_mid / (mag_mid + 0.35 * mag_side + 1e-6), 0.35, 1.0)
    vocal_spec = mag_harm * center_w

    t_frames = np.arange(N_FRAMES, dtype=np.float32) / FPS

    def band_rms(mag, f_lo, f_hi):
        m = (f_stft >= f_lo) & (f_stft <= f_hi)
        e = np.sqrt(np.mean(mag[m, :] ** 2, axis=0) + 1e-12)
        return np.interp(t_frames, t_stft, e).astype(np.float32)

    def norm97(x):
        p = np.percentile(x, 97) + 1e-6
        return np.clip(x / p, 0.0, 1.25).astype(np.float32)

    kick_env = norm97(band_rms(mag_perc, 35, 130))
    snare_env = norm97(band_rms(mag_perc, 180, 2200))
    bass_env = norm97(band_rms(mag_harm, 55, 220))
    high_env = norm97(band_rms(mag_mid, 3800, 13000))
    total_env = norm97(band_rms(mag_mid, 40, 14000))

    kick_hit = norm97(np.maximum(0.0, np.diff(kick_env, prepend=kick_env[0])))
    snare_hit = norm97(np.maximum(0.0, np.diff(snare_env, prepend=snare_env[0])))

    # Vocal formant bands on harmonic-isolated spectrum (Meiko alto/mezzo voice)
    v_f1_lo = band_rms(vocal_spec, 260, 540)   # F1 low (I, U)
    v_f1_hi = band_rms(vocal_spec, 540, 1000)  # F1 high (A, E, O)
    v_f2_lo = band_rms(vocal_spec, 1000, 1650) # F2 back (A, O, U)
    v_f2_hi = band_rms(vocal_spec, 1650, 3000) # F2 front (I, E)
    v_sib = band_rms(vocal_spec, 4200, 8200)

    # Syllabic dynamics: vocals have rich 2-8 Hz envelope fluctuation unlike steady pads
    v_band = 0.30 * v_f1_lo + 0.90 * v_f1_hi + 0.80 * v_f2_lo + 0.70 * v_f2_hi
    v_slow = smooth_env(v_band, 29)
    v_fast = smooth_env(v_band, 3)
    v_syllable = np.abs(v_fast - v_slow) / (v_slow + 1e-4)

    # Combine harmonic vocal energy + syllabic activity, gate silence/fadeout cleanly
    v_norm = norm97(v_fast)
    vocal_env = np.clip(v_norm * (0.55 + 0.70 * np.clip(v_syllable * 2.2, 0.0, 1.0)), 0.0, 1.0)
    # Soft intro fade-in (first 10s mostly instrumental intro) & outro fade-out (>233s silence)
    intro_gate = np.clip((t_frames - 8.5) / 3.5, 0.0, 1.0)
    outro_gate = np.clip((234.5 - t_frames) / 2.5, 0.0, 1.0)
    vocal_env = vocal_env * (0.15 + 0.85 * intro_gate) * outro_gate
    vocal_env = np.where(vocal_env > 0.12, (vocal_env - 0.12) / 0.88, 0.0)
    vocal_env = smooth_env(vocal_env, 3).astype(np.float32)

    # Exact BPM detection around 135-145 BPM
    ac = np.correlate(kick_hit - kick_hit.mean(), kick_hit - kick_hit.mean(), mode="full")
    ac = ac[len(ac)//2:]
    best_bpm, best_sc = 140.0, -1.0
    for bpm_20 in range(2720, 2880):
        bpm = bpm_20 / 20.0
        bf = 60.0 * FPS / bpm
        sc = sum(ac[int(round(bf * m))] for m in (1, 2, 4, 8) if int(round(bf * m)) < len(ac))
        if sc > best_sc:
            best_sc, best_bpm = sc, bpm

    beat_sec = 60.0 / best_bpm
    best_ph, best_psc = 0.0, -1.0
    for k in range(48):
        ph = beat_sec * k / 48.0
        idx = np.clip(np.round(np.arange(ph, DURATION, beat_sec) * FPS).astype(int), 0, N_FRAMES - 1)
        sc = float(np.mean(kick_hit[idx]))
        if sc > best_psc:
            best_psc, best_ph = sc, ph

    beat_pos = ((t_frames - best_ph) / beat_sec).astype(np.float32)
    beat_phase = np.mod(beat_pos, 1.0).astype(np.float32)
    beat_pulse = np.exp(-6.0 * beat_phase).astype(np.float32)

    # Formant-driven A/I/U/E/O visemes + natural syllable articulation pulse
    eps = 1e-5
    f1_open = np.clip(v_f1_hi / (v_f1_lo + v_f1_hi + eps), 0.0, 1.0)
    f2_front = np.clip(v_f2_hi / (v_f2_lo + v_f2_hi + eps), 0.0, 1.0)
    sib_n = norm97(v_sib)

    # Articulation rhythm prevents locked-open jaw during held phrases
    art_wave = 0.65 + 0.35 * np.clip(v_syllable * 3.0, 0.0, 1.0) * (0.5 + 0.5 * np.sin(2.0 * np.pi * beat_pos * 2.0))
    v_art = vocal_env * art_wave

    vis_a = smooth_env(v_art * np.clip(f1_open * 1.45 * (1.0 - 0.50 * f2_front), 0.0, 1.0), 3)
    vis_e = smooth_env(v_art * np.clip(f1_open * 1.25 * f2_front * 1.30, 0.0, 1.0), 3)
    vis_i = smooth_env(v_art * np.clip((1.0 - f1_open) * 1.35 * f2_front * 1.35, 0.0, 1.0), 3)
    vis_o = smooth_env(v_art * np.clip(f1_open * 1.25 * (1.0 - f2_front) * 1.35, 0.0, 1.0), 3)
    vis_u = smooth_env(v_art * np.clip((1.0 - f1_open) * 1.35 * (1.0 - f2_front) * 1.35, 0.0, 1.0), 3)

    jaw_open = np.clip(0.85 * vis_a + 0.55 * vis_e + 0.65 * vis_o + 0.25 * vis_i + 0.28 * vis_u + 0.22 * v_art, 0.0, 1.0)
    lip_wide = np.clip(0.85 * vis_i + 0.65 * vis_e - 0.45 * vis_u - 0.30 * vis_o + 0.15 * sib_n * vocal_env, -0.5, 1.0)
    lip_round = np.clip(0.95 * vis_u + 0.72 * vis_o - 0.35 * vis_i, 0.0, 1.0)

    # Vocal pitch brightness proxy for eyebrow & head-tilt emotional lifts
    vm = (f_stft >= 280) & (f_stft <= 3200)
    vf = f_stft[vm][:, None]
    vs = vocal_spec[vm, :] + 1e-9
    v_cent = np.interp(t_frames, t_stft, np.sum(vf * vs, axis=0) / np.sum(vs, axis=0))
    v_bright = np.clip((v_cent - 680.0) / 1450.0, 0.0, 1.0).astype(np.float32)

    np.savez(
        OUT_NPZ,
        t=t_frames,
        bpm=np.float32(best_bpm),
        beat_phase0=np.float32(best_ph),
        beat_pos=beat_pos,
        beat_phase=beat_phase,
        beat_pulse=beat_pulse,
        kick_env=kick_env,
        kick_hit=kick_hit,
        snare_hit=snare_hit,
        bass_env=bass_env,
        high_env=high_env,
        total_env=total_env,
        vocal_env=vocal_env,
        v_bright=v_bright,
        vis_a=vis_a.astype(np.float32),
        vis_i=vis_i.astype(np.float32),
        vis_u=vis_u.astype(np.float32),
        vis_e=vis_e.astype(np.float32),
        vis_o=vis_o.astype(np.float32),
        jaw_open=jaw_open.astype(np.float32),
        lip_wide=lip_wide.astype(np.float32),
        lip_round=lip_round.astype(np.float32),
    )

    blocks = []
    for s in range(0, int(DURATION), 5):
        i0, i1 = s * FPS, min((s + 5) * FPS, N_FRAMES)
        blocks.append({
            "t": f"{s//60}:{s%60:02d}",
            "E": round(float(total_env[i0:i1].mean()), 2),
            "V": round(float(vocal_env[i0:i1].mean()), 2),
            "J": round(float(jaw_open[i0:i1].mean()), 2),
            "K": round(float(kick_env[i0:i1].mean()), 2),
        })
    with open(OUT_JSON, "w") as f:
        json.dump({"bpm": round(best_bpm, 2), "beat_phase0": round(best_ph, 4), "frames": N_FRAMES, "blocks": blocks}, f, indent=2)

    print(f"HPSS Audio Analysis complete -> BPM={best_bpm:.2f}, phase0={best_ph:.3f}s")
    for b in blocks:
        print(f"  {b['t']} | E={b['E']:.2f} {'#'*int(b['E']*18):<18s} | V={b['V']:.2f} {'*'*int(b['V']*18):<18s} | J={b['J']:.2f}")


if __name__ == "__main__":
    analyze()
