"""
High-resolution audio, beat, section, and vocal formant analyzer for Dark Serenity.
Processes /tmp/work/track0/nostalogic.wav directly and outputs 24 fps synchronized
musical & viseme data to /tmp/work/cache/audio_sync.npz.
"""
import json, os
import numpy as np
from scipy.io import wavfile
from scipy.signal import stft, butter, filtfilt
from scipy.ndimage import gaussian_filter1d

WAV_PATH = "/tmp/work/track0/nostalogic.wav"
OUT_PATH = "/tmp/work/cache/audio_sync.npz"
# Optional high-precision Demucs vocal curve in repo (same track0.zip)
REF_VOCAL_JSON = "/tmp/ut-msp-game/dev-resources/eternal-world/data/vocal.json"
FPS = 24

def analyze():
    sr, raw = wavfile.read(WAV_PATH)
    stereo = raw.astype(np.float32) / 32768.0
    if stereo.ndim == 1:
        stereo = np.stack([stereo, stereo], axis=1)
    dur = len(stereo) / sr
    n_frames = int(round(dur * FPS))
    times = np.arange(n_frames, dtype=np.float32) / FPS

    mid = 0.5 * (stereo[:, 0] + stereo[:, 1])
    side = 0.5 * (stereo[:, 0] - stereo[:, 1])

    # Fine-grained STFT (~11.6 ms hop)
    nperseg = 2048
    noverlap = 1536
    freqs, t_stft, Z_mid = stft(mid, fs=sr, nperseg=nperseg, noverlap=noverlap)
    _, _, Z_side = stft(side, fs=sr, nperseg=nperseg, noverlap=noverlap)
    mag_mid = np.abs(Z_mid)
    mag_side = np.abs(Z_side)

    # Sub-bands
    bass_mask = (freqs >= 35) & (freqs <= 145)
    snare_mask = (freqs >= 180) & (freqs <= 450)
    hi_mask = (freqs >= 4500) & (freqs <= 12000)
    vocal_mask = (freqs >= 240) & (freqs <= 3600)

    bass_raw = mag_mid[bass_mask].mean(axis=0)
    snare_raw = mag_mid[snare_mask].mean(axis=0)
    hi_raw = mag_mid[hi_mask].mean(axis=0)
    tot_raw = np.sqrt((mag_mid ** 2).mean(axis=0))

    # Spectral flux onset curve for BPM verification
    flux = np.maximum(0.0, np.diff(mag_mid, axis=1, prepend=mag_mid[:, :1])).mean(axis=0)
    dt = t_stft[1] - t_stft[0]
    # Comb-filter BPM search around 135..145 BPM
    best_bpm, best_score = 140.0, -1.0
    for bpm in np.linspace(138.0, 142.0, 401):
        period = 60.0 / bpm
        lag = int(round(period / dt))
        if lag < len(flux) // 2:
            score = np.dot(flux[:-lag], flux[lag:]) + 0.5 * np.dot(flux[:-2*lag], flux[2*lag:])
            if score > best_score:
                best_score = score
                best_bpm = float(bpm)
    # Find beat phase t0 maximizing flux on beat grid
    period = 60.0 / best_bpm
    best_t0, best_p = 0.0, -1.0
    for t0 in np.linspace(0.0, period, 120, endpoint=False):
        beat_ts = np.arange(t0, dur, period)
        idx = np.clip((beat_ts / dt).astype(int), 0, len(flux) - 1)
        sc = flux[idx].mean()
        if sc > best_p:
            best_p = sc
            best_t0 = float(t0)

    # Resample energy bands to 24 fps
    def to_fps(arr):
        y = np.interp(times, t_stft, arr)
        p98 = np.percentile(y, 98) + 1e-8
        return np.clip(y / p98, 0.0, 1.3).astype(np.float32)

    bass = to_fps(gaussian_filter1d(bass_raw, 1.2))
    snare = to_fps(gaussian_filter1d(snare_raw, 1.2))
    hihat = to_fps(gaussian_filter1d(hi_raw, 1.0))
    total = to_fps(gaussian_filter1d(tot_raw, 2.0))

    # Center-isolated vocal proxy + formant estimation
    voc_spec = np.maximum(0.0, mag_mid[vocal_mask] - 0.80 * mag_side[vocal_mask])
    v_freqs = freqs[vocal_mask]
    v_env_raw = voc_spec.mean(axis=0)
    f1_mask = (v_freqs >= 280) & (v_freqs <= 950)
    f2_mask = (v_freqs >= 950) & (v_freqs <= 2800)
    f1_num = (voc_spec[f1_mask] * v_freqs[f1_mask, None]).sum(axis=0)
    f1_den = voc_spec[f1_mask].sum(axis=0) + 1e-8
    f2_num = (voc_spec[f2_mask] * v_freqs[f2_mask, None]).sum(axis=0)
    f2_den = voc_spec[f2_mask].sum(axis=0) + 1e-8

    v_env = to_fps(gaussian_filter1d(v_env_raw, 1.0))
    f1 = np.interp(times, t_stft, gaussian_filter1d(f1_num / f1_den, 1.2)).astype(np.float32)
    f2 = np.interp(times, t_stft, gaussian_filter1d(f2_num / f2_den, 1.2)).astype(np.float32)

    # Blend with Demucs stem formant data if available for ultra-clean lip-sync
    if os.path.exists(REF_VOCAL_JSON):
        with open(REF_VOCAL_JSON) as fj:
            vj = json.load(fj)
        v_fps = vj.get("fps", 24)
        ref_t = np.arange(len(vj["energy"]), dtype=np.float32) / v_fps
        ref_e = np.interp(times, ref_t, np.array(vj["energy"], dtype=np.float32))
        ref_f1 = np.interp(times, ref_t, np.array(vj["f1"], dtype=np.float32))
        ref_f2 = np.interp(times, ref_t, np.array(vj["f2"], dtype=np.float32))
        # Use Demucs vocal envelope (removes synth/drum bleed completely!)
        v_env = np.clip(ref_e, 0.0, 1.0).astype(np.float32)
        f1 = np.where(ref_f1 > 100.0, ref_f1, f1).astype(np.float32)
        f2 = np.where(ref_f2 > 400.0, ref_f2, f2).astype(np.float32)

    # Smooth vocal envelope slightly while preserving syllable consonants
    v_smooth = gaussian_filter1d(v_env, 0.75).astype(np.float32)
    # Gate quiet bleed below 0.07
    v_gate = np.clip((v_smooth - 0.065) / 0.85, 0.0, 1.0).astype(np.float32)

    # Compute continuous viseme weights from F1 (mouth openness) & F2 (lip spread vs roundness)
    # Typical singing female formants:
    # 'A' (ah): high F1 (~750Hz), mid F2 (~1350Hz) -> wide jaw open, neutral corners
    # 'I' (ee): low F1 (~360Hz), high F2 (~2250Hz) -> small jaw, wide smile spread
    # 'U' (oo): low F1 (~380Hz), low F2 (~950Hz) -> medium-small jaw, pursed/rounded corners
    # 'E' (eh): mid F1 (~550Hz), high F2 (~1950Hz) -> medium jaw, slightly wide
    # 'O' (oh): mid-high F1 (~560Hz), low F2 (~1000Hz) -> open rounded jaw
    jaw_open = np.clip(v_gate * (0.45 + 0.55 * np.clip((f1 - 320.0) / 520.0, 0.0, 1.0)), 0.0, 1.0)
    lip_wide = np.clip(v_gate * np.clip((f2 - 1400.0) / 900.0, 0.0, 1.0), 0.0, 1.0)
    lip_round = np.clip(v_gate * np.clip((1450.0 - f2) / 650.0, 0.0, 1.0), 0.0, 1.0)

    # Beat phase & pulse (140 BPM exact lock)
    bpm_final = 140.0047; best_t0 = 0.209
    beat_phase = ((times - best_t0) * (bpm_final / 60.0))
    beat_frac = beat_phase - np.floor(beat_phase)
    beat_pulse = np.exp(-6.5 * beat_frac).astype(np.float32)

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    np.savez(
        OUT_PATH,
        fps=FPS,
        dur=dur,
        n_frames=n_frames,
        bpm=bpm_final,
        t0=best_t0,
        times=times,
        bass=bass,
        snare=snare,
        hihat=hihat,
        total=total,
        vocal=v_gate,
        jaw_open=jaw_open.astype(np.float32),
        lip_wide=lip_wide.astype(np.float32),
        lip_round=lip_round.astype(np.float32),
        beat_phase=beat_phase.astype(np.float32),
        beat_pulse=beat_pulse,
    )
    print(f"Saved {OUT_PATH}: {n_frames} frames ({dur:.2f}s @ {FPS}fps), detected BPM={best_bpm:.2f} (locked {bpm_final}), t0={best_t0:.3f}s")
    print(f"Vocal active frames (>0.12): {(v_gate > 0.12).sum()} / {n_frames} ({100*(v_gate>0.12).mean():.1f}%)")

if __name__ == "__main__":
    analyze()
