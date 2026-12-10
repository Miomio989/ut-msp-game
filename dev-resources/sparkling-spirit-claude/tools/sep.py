"""Vocal stem separation (htdemucs, CPU) in memory-bounded windows -> /tmp/work/vocals_44k.npy (float16, 2xN)."""
import numpy as np, torch, subprocess, sys, time, gc
from demucs.pretrained import get_model
from demucs.apply import apply_model
SR = 44100; WIN = 24 * SR; OV = 2 * SR
subprocess.run(['/tmp/work/ffmpeg', '-y', '-loglevel', 'error', '-i', '/tmp/work/track0/nostalogic.mp4', '-ac', '2', '-ar', '44100', '-f', 'f32le', '/tmp/work/track_44k.f32'], check=True)
x = np.fromfile('/tmp/work/track_44k.f32', dtype=np.float32).reshape(-1, 2).T.copy(); N = x.shape[1]
print('audio', x.shape, flush=True); torch.set_num_threads(2)
model = get_model('htdemucs'); model.eval(); vi = model.sources.index('vocals')
ref = x.mean(0); mu, sd = float(ref.mean()), float(ref.std() + 1e-8)
out = np.zeros((2, N), np.float32); wsum = np.zeros(N, np.float32); t0 = time.time(); a = 0
while a < N:
    b = min(N, a + WIN + OV); seg = torch.from_numpy((x[:, a:b] - mu) / sd).float()[None]
    with torch.inference_mode(): s = apply_model(model, seg, device='cpu', split=True, segment=5.0, overlap=0.1, shifts=0, progress=False, num_workers=0)
    v = s[0, vi].numpy() * sd; n = b - a; w = np.ones(n, np.float32); f = min(OV, n)
    if a > 0: w[:f] = np.linspace(0, 1, f, dtype=np.float32)
    if b < N: w[-f:] = np.minimum(w[-f:], np.linspace(1, 0, f, dtype=np.float32))
    out[:, a:b] += v * w; wsum[a:b] += w; print('win', a / SR, 'done', round(time.time() - t0), flush=True); del s, seg, v; gc.collect(); a += WIN
np.save('/tmp/work/vocals_44k.npy', (out / np.maximum(wsum, 1e-6)).astype(np.float16)); print('saved', flush=True)
