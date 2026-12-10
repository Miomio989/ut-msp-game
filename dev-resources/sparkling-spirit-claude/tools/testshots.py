import numpy as np, subprocess, sys, time, os
from core import *
import world, charprep, look
from PIL import Image
t0 = time.time(); sc = Scene(); M = world.build(sc); print('built world', time.time() - t0, 's; lights', len(world.LIGHTS), 'flames', len(world.FLAMES))
ch = charprep.build_character(sc); sc.pack('/tmp/work/build/world.bin'); NP = sc.nbones
pal = np.zeros((NP, 3, 4)); pal[:, :3, :3] = np.eye(3)
def shot(cam, look_at, t=60, fov=52, inside=0.0, sh0=(0, 0, 0), r0=0.0, r1=150.0):
    f = np.array(look_at, float) - np.array(cam, float); f /= np.linalg.norm(f)
    p = dict(P_CAMPOS=cam, P_CAMFWD=f, P_CAMUP=[0, 1, 0], P_FOV=fov, P_APERT=0.0, P_FOCUS=10.0, P_SH0C=cam + f * 12, P_SH0R=22.0, P_SH1C=cam + f * 70, P_SH1R=r1)
    p.update(look.env(t, inside)); p.update(look.grade(t))
    Ls = np.array(world.LIGHTS, float); c = np.array(cam, float) + f * 8; d = np.linalg.norm(Ls[:, :3] - c, axis=1); Ls = Ls[np.argsort(d)[:48]]
    lights = np.zeros((len(Ls), 8)); lights[:, :7] = Ls[:, :7]
    return frame_bytes(p, lights, pal, [0] * len(sc.dyn), None, NP)
S = [((0, 15, -125), (0, 45, 250), 60, 50, 0, 150), ((0, 10, -52), (0, 16, 120), 60, 55, 0, 150), ((-12, 10, 66), (0, 32, 165), 60, 55, 0, 150), ((16, 9.5, 72), (0, 12, 96), 60, 50, 0, 80),
     ((0, 14, 152), (0, 15, 192), 100, 60, 1, 60), ((-26, 14, 153), (-48, 12.5, 174), 120, 60, 1, 60), ((-70, 13.5, 169), (-150, 14, 160), 200, 58, 0, 100), ((-30, 27.5, 158), (-62, 27, 182), 150, 60, 0, 100),
     ((-72, 9.5, 98), (-112, 9, 112), 80, 55, 0, 80), ((-20, 40, 40), (0, 40, 400), 30, 70, 0, 150), ((60, 60, 120), (-30, 55, 190), 10, 60, 0, 150), ((-140, 8, 140), (-60, 22, 190), 100, 50, 0, 150)]
data = b''.join(shot(c, l, t, fv, ins, r1=r1) for c, l, t, fv, ins, r1 in S)
t0 = time.time(); r = subprocess.run(['/tmp/work/build/render', '/tmp/work/build/world.bin', '640', '360', '960'], input=data, capture_output=True); print(r.stderr.decode()[-2600:], time.time() - t0)
raw = np.frombuffer(r.stdout, np.uint8).reshape(-1, 360, 640, 3); n = len(raw)
sheet = np.concatenate([np.concatenate(list(raw[i:i + 3]), 1) for i in range(0, n, 3)], 0); Image.fromarray(sheet).save('/tmp/work/build/world_sheet.jpg', quality=88); print('ok', sheet.shape)
