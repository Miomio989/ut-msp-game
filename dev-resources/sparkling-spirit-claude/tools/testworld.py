"""Smoke test: tiny world + Meiko in rest pose, 3 camera angles -> PNGs. Validates renderer/importer/pack pipeline."""
import numpy as np, subprocess, sys, os, time
from core import *
import tex, charprep
from PIL import Image

sc = Scene()
st = sc.static
d, n = tex.grass(512); gm = sc.material('grass', d, n, spec=0.05, gloss=10, tint=(1, 1, 1))
d, n = tex.marble(512, checker=4); mm = sc.material('marble', d, n, spec=0.9, gloss=120, refl=0.35)
d, n = tex.stone_blocks(512); sm = sc.material('stone', d, n, spec=0.2, gloss=20)
quad(st, (-80, 0, 80), (80, 0, 80), (80, 0, -80), (-80, 0, -80), gm, tile=6)
quad(st, (-3, 0.02, 3), (3, 0.02, 3), (3, 0.02, -3), (-3, 0.02, -3), mm, tile=3)
box(st, (0, 1.5, -4), (8, 3, 1), sm, 2.0)
ch = charprep.build_character(sc)
sc.pack('/tmp/work/build/test_world.bin')
NP = sc.nbones
# rest-pose palette: world = translation only; palette = I
pal = np.zeros((NP, 3, 4)); pal[:, :3, :3] = np.eye(3)
def mk(campos, look, t=0.0):
    f = np.array(look) - np.array(campos); f /= np.linalg.norm(f)
    p = dict(P_CAMPOS=campos, P_CAMFWD=f, P_CAMUP=[0, 1, 0], P_FOV=35, P_APERT=0.0, P_FOCUS=4, P_TIME=t, P_SUNDIR=[-0.5, 0.45, 0.4], P_SUNCOL=[3.2, 2.4, 1.6],
             P_AMBSKY=[0.30, 0.34, 0.45], P_AMBGND=[0.12, 0.10, 0.09], P_AMBINT=[0.03, 0.03, 0.04], P_FOGCOL=[0.55, 0.50, 0.55], P_FOGDENS=0.004, P_FOGFALL=0.05, P_FOGBASE=0, P_FOGSUN=1.0,
             P_SKYZEN=[0.12, 0.22, 0.45], P_SKYHOR=[0.95, 0.62, 0.42], P_SKYGLOW=[1.6, 0.8, 0.35], P_CLOUDLIT=[2.2, 1.3, 0.8], P_CLOUDSHD=[0.22, 0.2, 0.32], P_CLOUDCOV=0.6, P_CLOUDOFF=[0.0, 0.0], P_STARS=0,
             P_BLOOM=0.5, P_BLOOMTH=1.0, P_EXPO=1.0, P_VIG=0.25, P_SAT=1.05, P_CONTR=1.05, P_LIFT=[0.01, 0.01, 0.02], P_GAIN=[1.02, 1.0, 0.96], P_FADE=1.0, P_GODRAY=0.3,
             P_SH0C=[0, 1, 0], P_SH0R=6, P_SH1C=[0, 0, 0], P_SH1R=40, P_WATER=[0.02, 0.05, 0.06])
    return frame_bytes(p, None, pal, [1] * len(sc.dyn), None, NP)
shots = [((0, 1.0, 5.2), (0, 0.9, 0)), ((1.2, 1.55, 1.6), (0, 1.5, 0)), ((-3, 1.0, 3.5), (0, 0.9, 0))]
data = b''.join(mk(c, l) for c, l in shots)
t = time.time(); r = subprocess.run(['/tmp/work/build/render', '/tmp/work/build/test_world.bin', '640', '360', '1280'], input=data, capture_output=True); print(r.stderr.decode()[-1500:], time.time() - t)
raw = np.frombuffer(r.stdout, np.uint8).reshape(-1, 360, 640, 3)
Image.fromarray(np.concatenate(list(raw), 1)).save('/tmp/work/build/test_sheet.jpg', quality=90); print('ok', raw.shape)
