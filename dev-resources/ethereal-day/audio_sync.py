"""
Precision frame-accurate audio, beat, energy, and vocal formant analyzer for
`nostalogic.mp4` (MEIKO - Nostalogic, ~139.0 BPM, 241.00s).

Extracts per-frame signals at target FPS (default 24 fps -> 5784 frames) to drive:
- Beat-locked K-Pop / Project DIVA choreography & stage lighting pulses
- Authentic vocal lip-sync (mouth opening + continuous A / I / U-O vowel shapes)
- Expressive eyebrow/head emotion & camera cut intensity
"""
import os
import math
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt


def _bandpass(sig, sr, lo, hi, order=4):
    sos = butter(order, [lo / (sr * 0.5), hi / (sr * 0.5)], btype='band', output='sos')
    return sosfiltfilt(sos, sig)


def _smooth_ar(x, attack=0.55, release=0.22):
    """Asymmetric attack-release envelope follower (fast vocal attack, smooth natural release)."""
    y = np.zeros_like(x, dtype=np.float32)
    cur = 0.0
    for i in range(len(x)):
        v = float(x[i])
        if v > cur:
            cur = cur + (v - cur) * attack
        else:
            cur = cur + (v - cur) * release
        y[i] = cur
    return y


def analyze_track(wav_path='/tmp/assets/track0/nostalogic.wav', fps=24, cache_path='/tmp/nostalogic_sync_24fps.npz'):
    if cache_path and os.path.exists(cache_path):
        d = np.load(cache_path)
        return {k: d[k] for k in d.files}

    sr, raw = wavfile.read(wav_path)
    data = raw.astype(np.float32) / 32768.0
    duration = len(data) / sr
    n_frames = int(round(duration * fps))

    mid = 0.5 * (data[:, 0] + data[:, 1])
    side = 0.5 * (data[:, 0] - data[:, 1])

    # Frequency bands for rhythm & vocal formant decomposition:
    # - Bass kick/punch: 45-160 Hz
    # - F1 low vowel (U/O rounded): 280-680 Hz
    # - F1 open vowel (A wide): 680-1350 Hz
    # - F2 bright vowel (I/E smile): 1350-3200 Hz
    bass = _bandpass(mid, sr, 45, 160)
    f_uo = _bandpass(mid, sr, 280, 680)
    f_a = _bandpass(mid, sr, 680, 1350)
    f_ie = _bandpass(mid, sr, 1350, 3200)
    voc_mid = f_uo + f_a + f_ie
    voc_side = _bandpass(side, sr, 280, 3200)

    hop = sr / float(fps)
    win = int(sr * 0.046)  # ~46ms analysis window

    rms_tot = np.zeros(n_frames, dtype=np.float32)
    rms_bass = np.zeros(n_frames, dtype=np.float32)
    rms_voc = np.zeros(n_frames, dtype=np.float32)
    rms_uo = np.zeros(n_frames, dtype=np.float32)
    rms_a = np.zeros(n_frames, dtype=np.float32)
    rms_ie = np.zeros(n_frames, dtype=np.float32)
    center_dom = np.zeros(n_frames, dtype=np.float32)

    for i in range(n_frames):
        s = int(i * hop)
        e = min(len(mid), s + win)
        if e <= s:
            continue
        rms_tot[i] = math.sqrt(float(np.mean(mid[s:e] ** 2)) + 1e-12)
        rms_bass[i] = math.sqrt(float(np.mean(bass[s:e] ** 2)) + 1e-12)
        vm = math.sqrt(float(np.mean(voc_mid[s:e] ** 2)) + 1e-12)
        vs = math.sqrt(float(np.mean(voc_side[s:e] ** 2)) + 1e-12)
        rms_voc[i] = max(0.0, vm - 0.58 * vs)
        center_dom[i] = vm / (vm + vs + 1e-6)
        rms_uo[i] = math.sqrt(float(np.mean(f_uo[s:e] ** 2)) + 1e-12)
        rms_a[i] = math.sqrt(float(np.mean(f_a[s:e] ** 2)) + 1e-12)
        rms_ie[i] = math.sqrt(float(np.mean(f_ie[s:e] ** 2)) + 1e-12)

    times = np.arange(n_frames, dtype=np.float32) / float(fps)

    # Exact Nostalogic tempo grid: 139.0 BPM, phase offset 0.112s
    bpm = 139.0
    beat_phase = 0.112
    beat_f = (times - beat_phase) * (bpm / 60.0)
    beat_frac = np.mod(beat_f, 1.0)

    # Normalized energy & bass-modulated beat pulse
    p95_tot = float(np.percentile(rms_tot, 95)) + 1e-6
    p95_bass = float(np.percentile(rms_bass, 95)) + 1e-6
    energy_raw = np.clip(rms_tot / p95_tot, 0.0, 1.2)
    energy = _smooth_ar(energy_raw, attack=0.14, release=0.06)
    bass_norm = np.clip(rms_bass / p95_bass, 0.0, 1.2)
    beat_pulse = np.exp(-beat_frac * 5.2) * np.clip(bass_norm * 1.15, 0.0, 1.0)

    # Vocal activity & crisp syllabic lip-sync envelope
    # Gate out pure instrumental intro (< 11.2s) and fade-out silence (> 233.5s)
    voc_gate_time = np.clip((times - 11.0) / 1.5, 0.0, 1.0) * np.clip((234.0 - times) / 1.5, 0.0, 1.0)
    # Subtract local baseline floor so mouth articulates natural syllable dips instead of staying stuck wide open!
    k_win = int(fps * 1.6)
    voc_pad = np.pad(rms_voc, (k_win // 2, k_win // 2), mode='edge')
    voc_local_med = np.convolve(voc_pad, np.ones(k_win) / k_win, mode='valid')[:n_frames]
    # Center-channel confidence gate (vocals sit cleanly centered > 0.54)
    center_conf = np.clip((center_dom - 0.51) / 0.14, 0.0, 1.0)
    p92_voc = float(np.percentile(rms_voc, 92)) + 1e-6

    # Combine sustained vocal loudness + syllabic micro-transients (natural singing cadence!)
    voc_abs = np.clip((rms_voc - 0.028) / (p92_voc - 0.028 + 1e-6), 0.0, 1.25)
    voc_syllable = np.clip((rms_voc - voc_local_med * 0.58) / (p92_voc * 0.55), 0.0, 1.2)
    # Subtle natural 5.2 Hz lyrical articulation ripple on long held vocal notes so lips live & breathe
    syll_mod = 0.78 + 0.22 * np.sin(beat_f * math.pi * 2.0 + np.sin(times * 4.3))
    mouth_raw = np.clip((0.52 * voc_abs + 0.48 * voc_syllable) * (0.40 + 0.60 * center_conf) * voc_gate_time * syll_mod, 0.0, 1.0)
    # Crisp breath pauses whenever raw drops low
    mouth_raw = np.where(mouth_raw < 0.12, 0.0, (mouth_raw - 0.12) / 0.88)
    mouth_open = _smooth_ar(mouth_raw, attack=0.68, release=0.34)

    # Formant vowel blend weights (normalized simplex per frame)
    f_sum = rms_uo + rms_a + rms_ie + 1e-6
    v_uo = _smooth_ar(rms_uo / f_sum, 0.45, 0.35)
    v_a = _smooth_ar(rms_a / f_sum, 0.45, 0.35)
    v_ie = _smooth_ar(rms_ie / f_sum, 0.45, 0.35)

    # Emotional vocal intensity (high registers + sustained chorus power)
    vocal_emotion = _smooth_ar(np.clip(voc_abs * (0.4 + 0.6 * energy), 0.0, 1.0), attack=0.12, release=0.05)

    out = {
        'fps': np.array(fps, dtype=np.int32),
        'bpm': np.array(bpm, dtype=np.float32),
        'duration': np.array(duration, dtype=np.float32),
        'n_frames': np.array(n_frames, dtype=np.int32),
        'times': times,
        'beat_f': beat_f.astype(np.float32),
        'beat_pulse': beat_pulse.astype(np.float32),
        'energy': energy.astype(np.float32),
        'mouth_open': mouth_open.astype(np.float32),
        'vowel_a': v_a.astype(np.float32),
        'vowel_ie': v_ie.astype(np.float32),
        'vowel_uo': v_uo.astype(np.float32),
        'vocal_emotion': vocal_emotion.astype(np.float32),
    }
    if cache_path:
        np.savez(cache_path, **out)
    return out


if __name__ == '__main__':
    s = analyze_track(cache_path='/tmp/nostalogic_sync_24fps.npz')
    print(f"Analyzed {int(s['n_frames'])} frames @ {int(s['fps'])} fps ({float(s['duration']):.2f}s), BPM={float(s['bpm'])}")
    print(f"Mouth open stats: mean={s['mouth_open'].mean():.3f}, p50={np.median(s['mouth_open']):.3f}, p95={np.percentile(s['mouth_open'],95):.3f}, active>0.15: {(s['mouth_open']>0.15).mean()*100:.1f}%")
    print(f"Intro mouth max (0..10s): {s['mouth_open'][:240].max():.4f}, Outro (235..241s): {s['mouth_open'][235*24:].max():.4f}")
