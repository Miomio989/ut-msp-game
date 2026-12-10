"""Lilium Abyss - Meiko performance: 214-bone IK rig, beat choreography, lip-sync,
secondary dynamics, prop interaction, VFX sprites, camera direction, frame writer."""
import numpy as np, pickle, sys, time, json, os
from worldlib import *
import scene_lilium as SL

FPS = 24; DUR = 241.0; NF = int(DUR * FPS); S = 0.72
b_, m_ = pickle.load(open('/tmp/work/meiko.pkl', 'rb'))
sk = Skeleton(b_, True); sk.rest *= S; sk.local_off *= S
N = sk.n; ix = sk.idx; par = sk.parent; loff = sk.local_off

AU = json.load(open('/home/z/my-project/ut-msp-game/dev-resources/eternal-world/data/vocal.json'))
VOC = np.array(AU['energy'], np.float32); F1 = np.array(AU['f1'], np.float32); F2 = np.array(AU['f2'], np.float32)
VOC = np.pad(VOC, (0, max(0, NF - len(VOC))), mode='edge'); F1 = np.pad(F1, (0, max(0, NF - len(F1))), mode='edge'); F2 = np.pad(F2, (0, max(0, NF - len(F2))), mode='edge')
BPM = 140.0; T0 = 0.209; PER = 60.0 / BPM
def beat_t(b): return T0 + b * PER
def t_beat(t): return (np.asarray(t, float) - T0) / PER
tt = np.arange(NF) / FPS
BP = t_beat(tt)

ss = lambda x, a=0.0, b=1.0: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x, float) - a) / (b - a), 0, 1))
clip = np.clip
def unit(v): return v / (np.linalg.norm(v) + 1e-12)
def rod(th):
    th = np.atleast_2d(th); a = np.linalg.norm(th, axis=1); ax = th / np.maximum(a, 1e-9)[:, None]
    K = np.zeros((len(th), 3, 3)); K[:, 0, 1] = -ax[:, 2]; K[:, 0, 2] = ax[:, 1]; K[:, 1, 0] = ax[:, 2]; K[:, 1, 2] = -ax[:, 0]; K[:, 2, 0] = -ax[:, 1]; K[:, 2, 1] = ax[:, 0]
    return np.eye(3) + np.sin(a)[:, None, None] * K + (1 - np.cos(a))[:, None, None] * (K @ K)
def frame3(x, p):
    x = unit(x); z = np.cross(x, p); z = unit(z); y = np.cross(z, x); return np.stack([x, y, z], 1)
def two_bone(A, T, l1, l2, pole, d10, d20, p0):
    v = T - A; d = np.linalg.norm(v); u = v / max(d, 1e-9); dc = clip(d, abs(l1 - l2) + 1e-3, l1 + l2 - 1e-4)
    ca = (l1 * l1 + dc * dc - l2 * l2) / (2 * l1 * dc); sa = np.sqrt(max(0, 1 - ca * ca))
    p = pole - u * (pole @ u)
    if np.linalg.norm(p) < 1e-6: p = np.cross(u, [1, 0, 0])
    p = unit(p); B = A + u * l1 * ca + p * l1 * sa; C = A + u * dc
    return frame3(B - A, p) @ frame3(d10, p0).T, frame3(C - B, p) @ frame3(d20, p0).T
def fk2(Rl, Tl, root_t):
    Rw = np.empty((N, 3, 3)); Pw = np.empty((N, 3))
    for i in range(N):
        p = par[i]
        if p < 0: Rw[i] = Rl[i]; Pw[i] = sk.rest[i] + root_t
        else: Rw[i] = Rw[p] @ Rl[i]; Pw[i] = Pw[p] + Rw[p] @ (loff[i] + Tl[i])
    return Rw, Pw

SIDE = {'p': +1, 'm': -1}
def bn(side, what):
    nm = 'right' if side == 'p' else 'left'; return ix[what.replace('#', nm)]
ARM = {s: dict(c=bn(s, 'collar #'), sh1=bn(s, 'arm # shoulder 1'), sh2=bn(s, 'arm # shoulder 2'), el=bn(s, 'arm # elbow'), wr=bn(s, 'arm # wrist')) for s in 'pm'}
LEG = {s: dict(th=bn(s, 'leg # thigh'), kn=bn(s, 'leg # knee'), an=bn(s, 'leg # ankle'), to=bn(s, 'leg # toes')) for s in 'pm'}
for s in 'pm':
    a = ARM[s]; A_ = sk.rest[a['sh2']]; B_ = sk.rest[a['el']]; C_ = sk.rest[a['wr']]; a.update(l1=np.linalg.norm(B_ - A_), l2=np.linalg.norm(C_ - B_), d10=unit(B_ - A_), d20=unit(C_ - B_))
    l = LEG[s]; H_ = sk.rest[l['th']]; K_ = sk.rest[l['kn']]; Q_ = sk.rest[l['an']]; l.update(l1=np.linalg.norm(K_ - H_), l2=np.linalg.norm(Q_ - K_), d10=unit(K_ - H_), d20=unit(Q_ - K_))
ANK_Y = sk.rest[LEG['p']['an']][1]; ANK_X = sk.rest[LEG['p']['an']][0]; ANK_Z = sk.rest[LEG['p']['an']][2]
HIP_Y = sk.rest[ix['root hips']][1]
JAW = ix['head jaw']; LLIP = [ix['head lip lower left 1'], ix['head lip lower right 1'], ix['head lip lower middle']]
ULIP = [ix['head lip upper left'], ix['head lip upper right'], ix['head lip upper middle']]; CORN = {'m': ix['head mouth corner left'], 'p': ix['head mouth corner right']}
UPLID = [ix[n] for n in ['head eyelid upper left 1', 'head eyelid upper left 2', 'head eyelid upper left 3', 'head eyelid upper right 1', 'head eyelid upper right 2', 'head eyelid upper right 3', 'head eyelash left', 'head eyelash right']]
LOLID = [ix[n] for n in ['head eyelid lower left 1', 'head eyelid lower left 2', 'head eyelid lower left 3', 'head eyelid lower right 1', 'head eyelid lower right 2', 'head eyelid lower right 3']]
BROWS = [ix[n] for n in sk.names if 'eyebrow' in n]

# secondary dynamics
sec = [i for i, n in enumerate(sk.names) if any(k in n for k in ('hair ', 'skirt', 'feathers', 'ribbon', 'breast')) and 'unused' not in n]
def grp(n):
    if 'feathers' in n: return (3.4, 0.28, 1.0)
    if 'skirt' in n: return (3.2, 0.40, 0.8)
    if 'ribbon' in n: return (2.8, 0.34, 0.95)
    if 'breast' in n: return (4.6, 0.5, 0.32)
    return (2.6, 0.30, 0.9)
SP = np.array([grp(sk.names[i]) for i in sec]); Sidx = np.array(sec); Spar = par[Sidx]
dloc = np.zeros((len(sec), 3))
for k, i in enumerate(sec):
    ch = sk.children[i]; v = np.mean([loff[c] for c in ch], axis=0) if ch else loff[i]
    dloc[k] = unit(v) if np.linalg.norm(v) > 1e-6 else np.array([0, -1.0, 0])
class Dyn:
    def __init__(s): s.th = np.zeros((len(sec), 3)); s.om = np.zeros((len(sec), 3)); s.P = []; s.R = []
    def step(s, root, yrate):
        if len(s.P) >= 3:
            P1, P2, P3 = s.P[-1], s.P[-2], s.P[-3]; a = clip((P1[Spar] - 2 * P2[Spar] + P3[Spar]) * FPS * FPS, -45, 45)
            Rp = s.R[-1][Spar]; fl = -np.einsum('nji,nj->ni', Rp, a); r = P1[Spar] - root; r[:, 1] = 0; fl += np.einsum('nji,nj->ni', Rp, yrate ** 2 * r * 1.0)
            eq = clip(np.cross(dloc, fl) / 9.81 * SP[:, 2:3] * 0.75, -0.95, 0.95); w0 = 2 * np.pi * SP[:, 0:1]; z = SP[:, 1:2]; h = 1 / FPS / 4
            for _ in range(4): s.om += (w0 * w0 * (eq - s.th) - 2 * z * w0 * s.om) * h; s.th += s.om * h
    def push(s, Pw, Rw):
        s.P.append(Pw.copy()); s.R.append(Rw.copy()); s.P = s.P[-3:]; s.R = s.R[-3:]

# ---------------------------------------------------------------- lip sync
def lipsync():
    e = VOC / (VOC.max() + 1e-9)
    o_raw = clip((e - 0.06) / 0.55, 0, 1) ** 0.9
    o = np.zeros(NF); cur = 0.0
    for i in range(NF):
        cur += (o_raw[i] - cur) * (0.70 if o_raw[i] > cur else 0.42); o[i] = cur
    vo = np.where(F1 > 0, clip((F1 - 400) / 420, 0, 1), 0.5)
    wide = np.where(F2 > 0, clip((F2 - 1650) / 600, -1, 1), 0.0)
    rnd = np.where(F2 > 0, clip((1500 - F2) / 550, 0, 1), 0.0) * (1 - 0.4 * vo)
    return o, vo, wide, rnd
LS = lipsync()
rngb = np.random.default_rng(7); BLINK = []
tb = 1.5
while tb < DUR:
    BLINK.append(tb); tb += rngb.uniform(2.2, 4.6)
def blink_amt(t):
    for bt in BLINK:
        d = t - bt
        if 0 <= d < 0.24: return float(np.sin(np.pi * d / 0.24) ** 1.4)
    return 0.0

# ---------------------------------------------------------------- control / moves
HOME = dict(sway=0.0, crouch=0.018, hip_yaw=0.0, tp=0.0, tr=0.0, ty=0.0, hp=0.0, hy=0.0, hr=0.0, look=0.75, yaw_add=0.0, smile=0.25)
for s in 'pm':
    HOME.update({'hx' + s: 0.17, 'hy' + s: -0.30, 'hz' + s: 0.03, 'hc' + s: 0.32, 'ht' + s: 0.0, 'hf' + s: 0.0, 'hp' + s: 0.0, 'fx' + s: 0.0, 'fz' + s: 0.0, 'fl' + s: 0.0, 'fy' + s: 0.0})
def hand(s, x, y, z, curl=0.3, tw=0.0, fl=0.0, pole=0.0): return {'hx' + s: x, 'hy' + s: y, 'hz' + s: z, 'hc' + s: curl, 'ht' + s: tw, 'hf' + s: fl, 'hp' + s: pole}
def foot(s, fx=0.0, fz=0.0, lift=0.0, yaw=0.0): return {'fx' + s: fx, 'fz' + s: fz, 'fl' + s: lift, 'fy' + s: yaw}
tri_ = lambda x: 0.5 - 0.5 * np.cos(2 * np.pi * x)
def ease(x): return x * x * (3 - 2 * x)

def mv_idle(b, a, o):
    w = np.sin(np.pi * b / 2); c = dict(sway=0.022 * w, tr=-0.02 * w, hr=0.04 * w, look=0.8, hp=-0.015, smile=0.3)
    c.update(hand(a, 0.07, -0.05, 0.25, 0.35)); c.update(hand(o, 0.17, -0.30, 0.03, 0.3)); return c

def mv_breathe(b, a, o):
    w = 0.5 - 0.5 * np.cos(2 * np.pi * b / 4); c = dict(crouch=0.018 + 0.012 * w, tr=0.012 * np.sin(np.pi * b / 4), tp=-0.015 * w, smile=0.35 + 0.1 * w, look=0.85)
    c.update(hand(a, 0.12, -0.12 + 0.02 * w, 0.20, 0.3)); c.update(hand(o, 0.12, -0.12 - 0.02 * w, 0.20, 0.3)); return c

def mv_sway_wave(b, a, o):
    w = np.sin(np.pi * b / 2); sg = SIDE[a]; ph = 2 * np.pi * b / 4
    c = dict(sway=0.045 * w * sg, tr=-0.055 * w * sg, hr=0.07 * w, ty=0.10 * np.sin(np.pi * b / 4), crouch=0.02 + 0.012 * (1 - np.cos(np.pi * b)), smile=0.55, look=0.9)
    c.update(hand(a, 0.28 + 0.08 * np.sin(ph), 0.18 + 0.10 * np.cos(ph), 0.10, 0.12, fl=0.35 * np.sin(ph), pole=0.55)); c.update(hand(o, 0.06, -0.02, 0.26, 0.28))
    c.update(foot(o, 0.0, -0.02, 0.015 * (1 - np.cos(np.pi * b)) * 0.5, 0.12)); return c

def mv_step_touch(b, a, o):
    k = int(b // 2) % 2; u = b % 2; sgn = (1 if k == 0 else -1) * SIDE[a]; e = float(ease(u)); lift = 0.075 * np.sin(np.pi * clip(u, 0, 1))
    sw = 0.09 * sgn * np.sin(np.pi * b / 2)
    c = dict(sway=-sw * 0.8, crouch=0.022 + 0.014 * (1 - np.cos(np.pi * b)), tr=sw * 0.9, ty=0.11 * sgn * e, smile=0.55, hr=0.06 * sgn)
    side = a if k == 0 else o
    c.update(foot(side, 0.10 * (1 - abs(1 - 2 * e)), 0.0, lift)); ph = np.pi * b / 2
    c.update(hand(a, 0.27, 0.0 + 0.09 * np.sin(ph), 0.12, 0.2, pole=0.35)); c.update(hand(o, 0.27, 0.0 - 0.09 * np.sin(ph), 0.12, 0.2, pole=0.35)); return c

def mv_heart(b, a, o):
    up = float(ss(b, 0.3, 1.8) * (1 - ss(b, 3.6, 4.8))); ch = float(ss(b, 3.6, 5.0) * (1 - ss(b, 6.2, 7.4)))
    c = dict(hr=0.12 * np.sin(np.pi * b / 2), smile=0.85, look=0.95, crouch=0.02 + 0.012 * tri_(b), tp=0.03 * up, hp=0.04 * ch, sway=0.018 * np.sin(np.pi * b / 2))
    for s in (a, o):
        c.update(hand(s, 0.045, 0.26 * up + 0.02 * (1 - up), 0.20 + 0.03 * ch, 0.55, tw=0.75 * SIDE[s] * up, pole=0.25))
    c.update(foot(a, 0.02, 0.0, 0.0, 0.0)); return c

def mv_sweep(b, a, o):
    ph = 2 * np.pi * b / 4; sg = SIDE[a]
    c = dict(tr=0.09 * np.sin(ph) * sg, ty=0.13 * np.cos(ph) * sg, tp=0.035, crouch=0.025 + 0.010 * tri_(b * 2), sway=0.035 * np.sin(ph) * sg, hr=-0.07 * np.sin(ph) * sg, smile=0.65, look=0.85)
    c.update(hand(a, 0.24 + 0.22 * np.cos(ph), 0.08 + 0.26 * np.sin(ph), 0.12, 0.12, fl=0.3, pole=0.8))
    c.update(hand(o, 0.24 + 0.22 * np.cos(ph + np.pi), 0.08 + 0.26 * np.sin(ph + np.pi), 0.12, 0.12, fl=0.3, pole=0.8))
    c.update(foot(a, 0.03 + 0.04 * np.sin(ph), 0.0, 0.025 * max(0, np.sin(ph)))); return c

def mv_point(b, a, o):
    e = float(ss(b, 0.4, 1.5) * (1 - ss(b, 5.5, 7.0))); sg = SIDE[a]
    c = dict(tp=-0.04 * e, hp=-0.12 * e, hr=0.10 * e * sg, sway=0.035 * e * sg, smile=0.8, look=0.9, crouch=0.025 + 0.010 * tri_(b))
    c.update(hand(a, 0.12 + 0.02 * np.sin(2 * np.pi * b / 2), 0.12 + 0.28 * e, 0.10, 0.9, pole=0.55)); c.update(hand(o, 0.24, -0.16 * e - 0.1, 0.0, 0.45, pole=0.0)); c.update(foot(o, 0.02, -0.10 * e, 0.0, 0.08)); return c

def mv_reach(b, a, o):
    e = float(ss(b, 0.3, 1.4) * (1 - ss(b, 5.5, 7.0))); sg = SIDE[a]; pul = 0.03 * np.sin(2 * np.pi * b / 2)
    c = dict(tp=0.13 * e, hp=0.04, smile=0.9, look=1.0, crouch=0.03, hr=0.08 * sg * e, ty=-0.08 * sg * e)
    c.update(hand(a, 0.13, 0.05 + 0.03 * e + pul, 0.18 + 0.26 * e, 0.15, tw=-0.85 * sg * e, fl=0.35 * e, pole=0.15)); c.update(hand(o, 0.19, -0.03 * e - 0.1, 0.12 + 0.08 * e, 0.3))
    c.update(foot(a, 0.02, 0.08 * e, 0.0, 0.0)); return c

def mv_spin(b, a, o):
    e = float(ss(b, 0.8, 3.6)); sgn = SIDE[a]; hold = float(ss(b, 0.0, 0.8) * (1 - ss(b, 3.8, 4.4)))
    c = dict(yaw_add=(-2 * np.pi * e * sgn if b < 4.0 else 0.0), crouch=0.025 + 0.025 * np.sin(np.pi * clip(b / 4, 0, 1)), tr=0.0, smile=0.85, look=0.45 * (1 - hold) + 0.35, hp=-0.04)
    up = float(ss(b, 0.3, 1.1) * (1 - ss(b, 4.0, 4.9)))
    for s in (a, o): c.update(hand(s, 0.06, 0.26 * up - 0.28 * (1 - up), 0.08, 0.35, tw=0.55 * SIDE[s] * up, pole=0.45))
    c.update(foot(o, 0.0, -0.02, 0.14 * float(ss(b, 0.7, 1.3) * (1 - ss(b, 3.4, 4.0))), 0.0)); return c

def mv_open_arms(b, a, o):
    e = float(ss(b, 0.3, 1.8) * (1 - ss(b, 5.0, 6.5)))
    c = dict(tp=-0.06 * e, hp=0.06 * e, tr=0.0, smile=0.95, look=1.0, crouch=0.025 + 0.02 * e, hr=0.0)
    for s in (a, o):
        sg = SIDE[s]; c.update(hand(s, 0.30 * e + 0.10, 0.16 * e - 0.1, 0.10 + 0.06 * e, 0.2, tw=0.4 * sg * e, fl=0.5 * e, pole=0.7))
    return c

def mv_hair_tuck(b, a, o):
    e = float(ss(b, 0.2, 1.2) * (1 - ss(b, 4.6, 5.8)))
    c = dict(hr=0.06 * e, hp=-0.03 * e, smile=0.7, look=0.85, tp=0.02 * e, sway=0.02 * e)
    c.update(hand(a, 0.10, 0.20 * e - 0.05 * (1 - e), 0.22, 0.65, tw=0.5 * e, pole=0.3)); c.update(hand(o, 0.17, -0.28, 0.03, 0.3)); return c

MOVES = dict(idle=mv_idle, breathe=mv_breathe, sway_wave=mv_sway_wave, step_touch=mv_step_touch, heart=mv_heart,
             sweep=mv_sweep, point=mv_point, reach=mv_reach, spin=mv_spin, open_arms=mv_open_arms, hair_tuck=mv_hair_tuck)

# ================================================================ timeline / route
L_STRIDE = 0.78
SEGS = [(0, 8, 'hold', (-46.0, -10.0), (-46.0, -10.0), np.pi),
        (8, 18, 'walk', (-46.0, -10.0), (-30.0, 6.0), None),
        (18, 36, 'hold', (-30.0, 6.0), (-30.0, 6.0), np.pi),
        (36, 48, 'hold', (-28.0, 3.0), (-28.0, 3.0), np.pi),
        (48, 64, 'walk', (-28.0, 3.0), (0.0, 0.0), None),
        (64, 80, 'hold', (8.0, 0.0), (8.0, 0.0), np.pi / 2),
        (80, 92, 'walk', (8.0, 0.0), (46.0, 0.0), None),
        (92, 104, 'hold', (46.0, 0.0), (46.0, 0.0), np.pi / 2),
        (104, 124, 'walk', (46.0, 0.0), (118.0, 0.0), None),
        (124, 132, 'walk', (118.0, 0.0), (132.0, 0.0), None),
        (132, 140, 'hold', (138.0, 0.0), (138.0, 0.0), np.pi / 2),
        (140, 150, 'walk', (140.0, 0.0), (172.0, 0.0), None),
        (150, 164, 'hold', (186.0, 0.0), (186.0, 0.0), np.pi / 2),
        (164, 172, 'hold', (186.0, 0.0), (186.0, 0.0), np.pi / 2),
        (172, 241, 'hold', (132.0, 0.0), (132.0, 0.0), -np.pi / 2)]
JUMPS = [172.0]; JF = [int(round(j * FPS)) for j in JUMPS]
CUTS = [36.0, 48.0, 64.0, 92.0, 104.0, 124.0, 132.0, 140.0, 150.0, 164.0, 172.0, 196.0, 220.0]
PX = np.zeros(NF); PZ = np.zeros(NF); PY = np.zeros(NF); YAWT = np.zeros(NF); PHI = np.zeros(NF); WB = np.zeros(NF); SEGI = np.zeros(NF, int)
def build_path():
    pg = 0.0
    for k, (t0, t1, kind, a, b, yw) in enumerate(SEGS):
        i0 = int(round(t0 * FPS)); i1 = min(NF, int(round(t1 * FPS))); idx = np.arange(i0, i1); SEGI[idx] = k; a = np.array(a); b = np.array(b)
        if kind == 'hold': PX[idx] = a[0]; PZ[idx] = a[1]; YAWT[idx] = yw; PHI[idx] = pg
        else:
            b0, b1 = float(t_beat(t0)), float(t_beat(t1)); bb = BP[idx]; p = ss(bb - b0, 0, 1.2) * (1 - ss(bb - b1, -1.2, 0))
            dB = np.diff(np.concatenate([[BP[i0 - 1] if i0 > 0 else bb[0]], bb])); inc = p * dB; Lw = np.linalg.norm(b - a); sc = (Lw / L_STRIDE) / max(inc.sum(), 1e-6)
            cum = np.cumsum(inc * sc); d = (b - a) / Lw; PX[idx] = a[0] + d[0] * cum * L_STRIDE; PZ[idx] = a[1] + d[1] * cum * L_STRIDE; YAWT[idx] = np.arctan2(d[0], d[1]); WB[idx] = p; PHI[idx] = pg + cum; pg += cum[-1]
    for i in range(NF): PY[i] = SL.ground(PX[i], PZ[i])
    PY[tt >= 172.0] = SL.Y_ROOF
build_path()
YAW = np.zeros(NF); cur = YAWT[0]
for i in range(NF):
    if i in JF: cur = YAWT[i]
    d = (YAWT[i] - cur + np.pi) % (2 * np.pi) - np.pi; cur += d * (1 - np.exp(-1 / FPS / 0.42)); YAW[i] = cur

CH_A = ['sway_wave', 'step_touch', 'heart', 'sweep', 'point', 'reach', 'spin', 'open_arms', 'hair_tuck']
CH_B = ['reach', 'sweep', 'spin', 'step_touch', 'point', 'open_arms', 'heart', 'sway_wave']
PLAN = [(18, 36, ['breathe', 'hair_tuck', 'heart', 'breathe', 'point', 'breathe']),
        (36, 48, ['open_arms', 'sweep', 'spin', 'sway_wave', 'heart', 'step_touch']),
        (48, 64, ['step_touch', 'sway_wave', 'reach', 'point', 'spin', 'sweep']),
        (64, 80, ['sweep', 'spin', 'step_touch', 'heart', 'reach', 'open_arms']),
        (92, 104, ['open_arms', 'sweep', 'spin', 'point', 'sway_wave', 'heart']),
        (104, 124, ['step_touch', 'sway_wave', 'hair_tuck', 'reach', 'point', 'spin']),
        (150, 164, ['breathe', 'heart', 'hair_tuck', 'breathe', 'sway_wave', 'point']),
        (172, 196, ['spin', 'open_arms', 'sweep', 'heart', 'reach', 'sway_wave', 'point', 'step_touch']),
        (196, 220, ['open_arms', 'heart', 'sweep', 'spin', 'sway_wave', 'open_arms'])]
def phrase_at(t, b):
    for (t0, t1, lst) in PLAN:
        if t0 <= t < t1:
            b0 = float(t_beat(t0)); k = int((b - b0) // 8); return lst[k % len(lst)], (b - b0) % 8, k
    return None, 0.0, 0

def props_on(t):
    return dict(rose=(12 <= t < 36), wand=(40 <= t < 48) or (64 <= t < 104) or (172 <= t < 196), fan=(48 <= t < 64),
                bottle=(150 <= t < 164), glass=(150 <= t < 164))

def controls(i):
    t = tt[i]; b = BP[i]; c = dict(HOME); name, bl, k = phrase_at(t, b)
    if name is not None and WB[i] < 0.01:
        a, o = ('p', 'm') if (k % 2 == 0) else ('m', 'p'); mv = MOVES[name](bl, a, o)
        env = float(ss(bl, 0, 0.8) * (1 - ss(bl, 7.2, 8.0))) if name not in ('breathe', 'idle') else 1.0
        for key, v in mv.items(): c[key] = HOME[key] + (v - HOME[key]) * env
    if WB[i] > 0.001:
        w = WB[i]; ph = PHI[i]
        for s in 'pm':
            par_ = 0 if s == 'p' else 1; u = ph % 1
            if (int(np.floor(ph)) + par_) % 2 == 0: z = -L_STRIDE / 2 + L_STRIDE * (0.5 - 0.5 * np.cos(np.pi * u)); lift = 0.085 * np.sin(np.pi * u)
            else: z = L_STRIDE / 2 - L_STRIDE * u; lift = 0.0
            c['fz' + s] = c['fz' + s] * (1 - w) + w * z * 0.9; c['fl' + s] = max(c['fl' + s] * (1 - w), w * lift); c['fx' + s] = -0.01
            c['hz' + s] = 0.03 + np.cos(np.pi * (ph + par_)) * 0.10 * w; c['hy' + s] = -0.30; c['hx' + s] = 0.17
        c['crouch'] = 0.018 + 0.017 * w * (0.5 - 0.5 * np.cos(2 * np.pi * ph)); c['ty'] = 0.09 * w * np.sin(np.pi * ph); c['hip_yaw'] = -0.09 * w * np.sin(np.pi * ph); c['smile'] = 0.6; c['look'] = 0.8
        k0 = SEGS[SEGI[i]][0]; bl2 = b - float(t_beat(k0)); kk = int(bl2 // 16); r16 = bl2 % 16
        if kk % 3 == 2 and 2 < r16 < 13 and not props_on(t)['wand']:
            ww = float(ss(r16, 2.5, 4) * (1 - ss(r16, 11, 12.5))) * w; ph2 = 2 * np.pi * bl2 / 4
            c['hxp'] = 0.17 + ww * (0.10 + 0.06 * np.sin(ph2)); c['hyp'] = -0.30 + ww * (0.48 + 0.05 * np.cos(ph2)); c['hzp'] = 0.03 + ww * 0.09; c['hpp'] = 0.45 * ww; c['hfp'] = 0.35 * ww * np.sin(ph2)
    # bench sit
    if t < 36.0:
        ws = 1 - float(ss(t, 34.6, 36.0)); c['crouch'] = c['crouch'] * (1 - ws) + (HIP_Y - 0.58) * ws; c['rdz'] = -0.10 * ws; c['tp'] += 0.04 * ws
        for s in 'pm': c['fz' + s] = c['fz' + s] * (1 - ws) + 0.30 * ws; c['fx' + s] = 0.02 * ws; c['fl' + s] = 0.02 * ws
        rs = float(ss(t, 20.5, 22.0) * (1 - ss(t, 25.5, 27.5)))
        c.update(hand('p', 0.06 + 0.03 * (1 - rs), -0.02 + 0.10 * rs, 0.24 + 0.02 * rs, 0.55, pole=0.25)); c['smile'] = 0.55; c['look'] = 0.7 + 0.25 * rs
        c['hy'] = -0.05 * rs; c['hr'] = 0.03 * rs
    # dining pour / toast / drink
    if 150 <= t < 164:
        pr = float(ss(t, 152.0, 153.4) * (1 - ss(t, 156.2, 157.6))); dr = float(ss(t, 158.4, 159.6) * (1 - ss(t, 161.0, 162.2)))
        c.update(hand('p', 0.10 * (1 - dr) + 0.05 * dr, -0.02 * (1 - dr) + 0.24 * dr, 0.34 * (1 - dr) + 0.16 * dr, 0.6, pole=0.2 + 0.4 * dr))
        c.update(hand('m', 0.20, 0.04 + 0.06 * pr, 0.32, 0.6, pole=0.1)); c['tp'] += 0.05 * pr; c['hp'] += 0.10 * pr; c['look'] = 0.85
        c['smile'] = 0.75
    # doors cast
    if 132 <= t < 139:
        e = float(ss(t, 132, 133.4) * (1 - ss(t, 137.6, 139.0)))
        c.update(hand('p', 0.16, 0.18 * e - 0.30 * (1 - e), 0.30 * e + 0.03 * (1 - e), 0.9, pole=0.8)); c['tp'] += 0.03 * e
    return c

# ---------------------------------------------------------------- pose solver
def wtarget(T, c, s):
    w = c.get('ww' + s, 0.0)
    return T if w <= 0 else T * (1 - w) + np.asarray(c['wt' + s]) * w
def solve(i, ctrl, dyn, cam):
    c = ctrl; t = tt[i]; yaw = YAW[i] + c['yaw_add']; R0 = rot_y(yaw)
    root = np.array([PX[i], PY[i], PZ[i]]) + R0 @ np.array([c.get('rdx', 0.0), 0, c.get('rdz', 0.0)])
    Rl = np.tile(np.eye(3), (N, 1, 1)); Tl = np.zeros((N, 3)); Rl[0] = R0
    pel = ix['root hips']; Tl[pel] = [c['sway'], -c['crouch'] + 0.006 * np.sin(2 * np.pi * BP[i]), 0.0]
    Rl[pel] = rot_y(c['hip_yaw']) @ rot_z(-0.9 * c['sway'])
    hp_w = root + np.array([0, 1.42, 0]); v = cam - hp_w; ya = np.arctan2(v[0], v[2]); ypr = (ya - yaw + np.pi) % (2 * np.pi) - np.pi
    lk = c['look'] * clip(0.0 + ((abs(ypr) < 2.0) * 1.0), 0, 1); pit = np.arctan2(-(v[1]), np.hypot(v[0], v[2]))
    hy = c['hy'] + lk * clip(ypr - c['ty'] * 0.6, -0.9, 0.9) * 0.8; hpit = c['hp'] + lk * clip(pit, -0.35, 0.35) * 0.6
    brt = 0.010 * np.sin(2 * np.pi * (tt[i] / 3.6))
    for k, (nm, sh) in enumerate([('spine lower', 0.28), ('spine middle', 0.34), ('spine upper', 0.38)]):
        Rl[ix[nm]] = rot_y(c['ty'] * sh) @ rot_x((c['tp'] + brt) * sh) @ rot_z(c['tr'] * sh)
    Rl[ix['head neck lower']] = rot_y(hy * 0.4) @ rot_x(hpit * 0.4) @ rot_z(c['hr'] * 0.4); Rl[ix['head neck upper']] = rot_y(hy * 0.6) @ rot_x(hpit * 0.6) @ rot_z(c['hr'] * 0.6)
    for s in 'pm':
        sg = SIDE[s]; lift = 0.28 * clip((c['hy' + s] + 0.1) / 0.35, -0.3, 1.0); Rl[ARM[s]['sh1']] = rot_z(sg * lift)
    th = dyn.th; Rl[Sidx] = rod(th)
    o, vo, wide, rnd = LS[0][i], LS[1][i], LS[2][i], LS[3][i]
    jaw = 0.02 + 0.30 * o * (0.45 + 0.55 * vo) + 0.025 * c['smile']
    Rj = rot_x(jaw); Rl[JAW] = Rj
    for l in LLIP: Rl[l] = rot_x(jaw * 0.6); Tl[l] += (Rj - np.eye(3)) @ (sk.rest[l] - sk.rest[JAW]) + np.array([0, 0, 0.0022 * rnd * o])
    for l in ULIP: Tl[l] += np.array([0, 0.0010 * o, 0.0016 * rnd * o])
    for s in 'pm':
        sg = SIDE[s]; Tl[CORN[s]] += np.array([sg * (0.0060 * wide * o + 0.0035 * c['smile'] - 0.0050 * rnd * o), 0.0030 * c['smile'] + 0.0020 * max(wide, 0) * o - 0.0015 * o, 0.0035 * rnd * o])
    bl = blink_amt(t) + 0.22 * c['smile'] * (1 if c['smile'] > 0.8 else 0)
    for l in UPLID: Rl[l] = rot_x(0.58 * bl)
    for l in LOLID: Rl[l] = rot_x(-0.18 * bl)
    rb = 0.004 * (1 if LS[1][i] > 0.7 else 0) + 0.003 * c['smile']
    for l in BROWS: Tl[l] += np.array([0, rb, 0])
    for s in 'pm':
        sg = SIDE[s]; cu = c['hc' + s]
        for k, chain in enumerate(FING[s]):
            mult = (0.35, 0.5, 0.4) if k == 0 else (0.75, 1.0, 0.9); ex = 0.0
            if k == 1 and c['hp' + s] > 0.7: ex = -cu * 0.95
            for j, bi in enumerate(chain): Rl[bi] = rot_z(-sg * (cu + ex) * mult[j] * 1.1)
    Rw, Pw = fk2(Rl, Tl, root)
    for s in 'pm':
        sg = SIDE[s]; a = ARM[s]; A = Pw[a['sh2']]; chest = Rw[ix['spine upper']]; P4 = Pw[ix['spine upper']]
        pole_l = unit((1 - c['hp' + s]) * np.array([sg * 0.55, -0.75, -0.45]) + c['hp' + s] * np.array([sg * 0.85, 0.35, -0.25]))
        T = P4 + chest @ np.array([sg * c['hx' + s], c['hy' + s], c['hz' + s]]); T = wtarget(T, c, s)
        Ru, Rlw = two_bone(A, T, a['l1'], a['l2'], chest @ pole_l, a['d10'], a['d20'], np.array([0, 0, -1.0]))
        Rl[a['sh2']] = Rw[a['sh1']].T @ Ru; Rl[a['el']] = Ru.T @ Rlw
        Rl[a['wr']] = rot_x(c['ht' + s]) @ rot_z(sg * -c['hf' + s] * 0.8)
        lg = LEG[s]; H = Pw[lg['th']]; fy = sg * (0.14 + c['fy' + s]); lat = sg * (abs(ANK_X) + c['fx' + s])
        tgt = root + R0 @ np.array([lat, 0.0, ANK_Z + c['fz' + s]]); tgt[1] = SL.ground(tgt[0], tgt[2]) + ANK_Y + c['fl' + s]
        pole_w = R0 @ unit(np.array([sg * 0.18, 0, 1.0]))
        Ru, Rlw = two_bone(H, tgt, lg['l1'], lg['l2'], pole_w, lg['d10'], lg['d20'], np.array([0, 0, 1.0]))
        Rl[lg['th']] = Rw[par[lg['th']]].T @ Ru; Rl[lg['kn']] = Ru.T @ Rlw
        Rfoot = rot_y(yaw + fy) @ rot_x(-0.25 * clip(c['fl' + s] / 0.1, 0, 1.6)); Rl[lg['an']] = Rlw.T @ Rfoot; Rl[lg['to']] = rot_x(0.35 * clip(c['fl' + s] / 0.1, 0, 1.5))
    Rw, Pw = fk2(Rl, Tl, root)
    return sk.skin(Rw, Pw), Rw, Pw, root
FING = {s: [[ix[f'arm {"right" if s=="p" else "left"} finger {k}{c}'] for c in 'abc'] for k in '12345'] for s in 'pm'}

# ---------------------------------------------------------------- props
IDM = np.array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0], np.float32); ZERO = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -100], np.float32)
SLOT = dict(doorL=214, doorR=215, curtL=216, curtR=217, rose=218, wand=219, fan=220, bottle=221, glass=222)
def hand_frame(s, Rw, Pw):
    a = ARM[s]; wr = a['wr']; R = Rw[wr]; f = unit(R @ unit(sk.rest[FING[s][2][0]] - sk.rest[wr])); sv = unit(R @ unit(sk.rest[FING[s][0][0]] - sk.rest[FING[s][3][0]]))
    return Pw[wr], f, sv, unit(np.cross(f, sv))
def basis(Y, ref):
    Y = unit(Y); X = np.cross(Y, ref)
    if np.linalg.norm(X) < 1e-4: X = np.cross(Y, [1, 0, 0])
    X = unit(X); Z = np.cross(X, Y); return np.stack([X, Y, Z], 1)
def prop_mats(i, Rw, Pw, on, t):
    out = {}; P, f, sv, pn = hand_frame('p', Rw, Pw); Pm, fm, svm, pm = hand_frame('m', Rw, Pw)
    def put(name, G, p): out[name] = np.concatenate([G, np.asarray(p)[:, None]], 1).reshape(12).astype(np.float32)
    if on['rose']:
        Y = unit(sv * 0.75 + f * 0.6); Y = Y if Y[1] > -0.2 else -Y
        put('rose', basis(Y, pn), P + f * 0.045)
    if on['wand']:
        Y = unit(f * 0.92 + np.array([0, 0.22, 0])); put('wand', basis(Y, pn), P + f * 0.05); out['_tip'] = P + f * 0.05 + Y * 0.42
    if on['fan']:
        Y = unit(np.array([0, 0.8, 0]) + f * 0.4); put('fan', basis(Y, pn) * 0.7, P + f * 0.05)
    if on['bottle']:
        pr = float(ss(t, 152.0, 153.4) * (1 - ss(t, 156.2, 157.6))); Y = unit(np.array([0, 1.0, 0]) * (1 - pr) + (np.array([np.sin(YAW[i]), -0.7, np.cos(YAW[i])]) * pr))
        put('bottle', basis(Y, pm), Pm + fm * 0.04)
    if on['glass']:
        Y = unit(np.array([0, 0.95, 0]) + f * 0.15); put('glass', basis(Y, pn), P + f * 0.04)
    return out
def dyn_extra(t, props, on):
    K = len(SLOT); out = np.tile(IDM, (K, 1))
    # doors open 132-138 about outer hinges
    th = np.radians(105) * float(ss(t, 132.0, 138.0)); X0 = 140.0
    for nm, sg in (('doorL', -1), ('doorR', 1)):
        a = -th * sg; R = rot_y(a); hp = np.array([X0 - 1.2, 0, sg * 9.9])
        M = np.concatenate([R, (hp - R @ hp)[:, None]], 1); out[SLOT[nm] - 214] = M.reshape(12)
    # curtains open 164-168 (scale about rod)
    sc = 1 - 0.78 * float(ss(t, 164.0, 168.0))
    for nm, sg in (('curtL', -1), ('curtR', 1)):
        hx = sg * 9.0; M = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, sc, hx * (1 - sc)]], np.float32); out[SLOT[nm] - 214] = M.reshape(12)
    for nm in ('rose', 'wand', 'fan', 'bottle', 'glass'): out[SLOT[nm] - 214] = props.get(nm, ZERO)
    return out

# ================================================================ camera
CPOS = np.stack([PX, PY, PZ], 1)
def fdir(y): return np.array([np.sin(y), 0, np.cos(y)])
CAM = np.zeros((NF, 3)); TGT = np.zeros((NF, 3)); FOV = np.full(NF, 0.6); DOFK = np.zeros(NF); ROLL = np.zeros(NF); SHOT = np.zeros(NF, int)
SHOTS = [(0, 8, 'establish'), (8, 14, 'walk_wide'), (14, 18, 'walk_front'), (18, 24, 'bench_wide'), (24, 29, 'bench_cu'),
         (29, 34, 'bench_profile'), (34, 36, 'bench_cu'), (36, 42, 'garden_orbit'), (42, 48, 'garden_low'),
         (48, 56, 'walk_front'), (56, 64, 'walk_side'), (64, 70, 'bridge_wide'), (70, 76, 'bridge_orbit'), (76, 80, 'bridge_low'),
         (80, 86, 'walk_front'), (86, 92, 'bridge_side'), (92, 98, 'bridge_orbit'), (98, 104, 'bridge_low'),
         (104, 112, 'walk_front'), (112, 120, 'walk_side'), (120, 124, 'facade_reveal'), (124, 128, 'stairs_low'),
         (128, 132, 'door_wide'), (132, 136, 'door_hero'), (136, 140, 'door_wide'), (140, 146, 'interior_walk'),
         (146, 150, 'interior_wide'), (150, 154, 'table_cu'), (154, 158, 'table_cu'), (158, 162, 'table_cu'),
         (162, 164, 'interior_wide'), (164, 168, 'curtain_cu'), (168, 172, 'interior_wide'),
         (172, 178, 'roof_wide'), (178, 184, 'roof_orbit'), (184, 190, 'roof_cu'), (190, 196, 'roof_low'),
         (196, 202, 'roof_cu'), (202, 208, 'final_crane'), (208, 214, 'final_wide'), (214, 220, 'final_cu'),
         (220, 228, 'outro_wide'), (228, 241, 'outro_sunset')]
def shot_of(t):
    for k, (a, b, kind) in enumerate(SHOTS):
        if a <= t < b: return k, (t - a) / max(b - a, 1e-6), kind
    return len(SHOTS) - 1, 1.0, SHOTS[-1][2]
def make_cam(i):
    t = tt[i]; k, u, kind = shot_of(t); c = CPOS[i]; y = YAW[i]; f = fdir(y); cam = c.copy(); tg = c + np.array([0, 1.05, 0]); fov = 0.58; dk = 5.0; roll = 0.0
    hh = np.array([np.sin(t * 1.7 + 1) * 0.012 + np.sin(t * 0.7) * 0.02, np.sin(t * 1.3) * 0.01, np.sin(t * 0.9 + 2) * 0.012])
    if kind == 'establish':
        cam = np.array([-105 + 20 * u, 46 - 8 * u, 88 - 22 * u]); tg = np.array([70, 30, 0]); fov = 0.62; dk = 0
    elif kind == 'walk_wide':
        cam = c + np.array([np.sin(y + 2.2) * 5.0, 2.2, np.cos(y + 2.2) * 5.0]); tg = c + np.array([0, 1.0, 0]); fov = 0.62
    elif kind == 'walk_front':
        cam = c + f * 3.6 + np.array([0.5, 1.35, 0]); tg = c + np.array([0, 1.15, 0]); fov = 0.55
    elif kind == 'walk_side':
        cam = c + np.array([np.sin(y + 1.5) * 3.0, 1.2, np.cos(y + 1.5) * 3.0]) + f * 0.5; tg = c + np.array([0, 1.1, 0]); fov = 0.58
    elif kind == 'bench_wide':
        cam = c + np.array([0.35, 1.25, -2.5]); tg = c + np.array([0, 1.02, 0.1]); fov = 0.48
    elif kind == 'bench_cu':
        cam = c + np.array([0.28, 1.16, -2.15]); tg = c + np.array([0, 1.00, 0.05]); fov = 0.38; dk = 12
    elif kind == 'bench_profile':
        cam = c + np.array([2.3, 1.25, -1.4]); tg = c + np.array([0, 1.05, 0]); fov = 0.5; dk = 7
    elif kind == 'garden_orbit':
        a = y + np.pi + 0.5 + 1.6 * u; d = 3.4; cam = c + np.array([np.sin(a) * d, 1.15 + 0.35 * u, np.cos(a) * d]); tg = c + np.array([0, 1.05, 0]); fov = 0.52; dk = 7
    elif kind == 'garden_low':
        cam = c + np.array([0.3, 0.55, -3.1]); tg = c + np.array([0, 1.35, 0]); fov = 0.68; dk = 4
    elif kind == 'bridge_wide':
        cam = c + np.array([-4.5, 1.6, 12.0]); tg = c + np.array([2.0, 2.0, 0]); fov = 0.62
    elif kind == 'bridge_orbit':
        a = y + 0.4 + 1.5 * u; d = 3.2; cam = c + np.array([np.sin(a) * d, 1.3, np.cos(a) * d]); tg = c + np.array([0, 1.05, 0]); fov = 0.5; dk = 6
    elif kind == 'bridge_low':
        cam = c + np.array([0.2, 0.55, -3.0]); tg = c + np.array([0, 1.4, 0]); fov = 0.7; dk = 4
    elif kind == 'bridge_side':
        cam = c + np.array([-0.5, 1.2, 4.2]); tg = c + np.array([0, 1.1, 0]); fov = 0.55; dk = 6
    elif kind == 'facade_reveal':
        cam = np.array([96 + 8 * u, 8 + 10 * u, 34 - 12 * u]); tg = np.array([140, 42 + 10 * u, 0]); fov = 0.6
    elif kind == 'stairs_low':
        cam = np.array([120, 3.0, 10]); tg = np.array([140, 22, 0]); fov = 0.66
    elif kind == 'door_wide':
        cam = np.array([104 + 6 * u, 10 + 3 * u, 26 - 8 * u]); tg = np.array([140, 26, 0]); fov = 0.62
    elif kind == 'door_hero':
        cam = np.array([128, 13, 7 - 2 * u]); tg = np.array([140, 20, 0]); fov = 0.52; dk = 6
    elif kind == 'interior_walk':
        cam = c + np.array([-4.0, 1.6, 3.2]); tg = c + np.array([0, 1.2, 0]); fov = 0.6
    elif kind == 'interior_wide':
        cam = np.array([150, 14.5, 11.0]); tg = np.array([202, 17, 0]); fov = 0.64
    elif kind == 'table_cu':
        cam = np.array([184.6, 11.7, 4.8]); tg = np.array([186.0, 9.6, 0.0]); fov = 0.5; dk = 7
    elif kind == 'curtain_cu':
        cam = np.array([206, 12.0, 2.0]); tg = np.array([214.5, 18, 0]); fov = 0.5; dk = 6
    elif kind == 'roof_wide':
        cam = np.array([136, 52.0, 11]); tg = np.array([126, 49.2, 0]); fov = 0.62
    elif kind == 'roof_orbit':
        a = 0.3 + 1.5 * u; d = 4.2; cam = np.array([132 + np.cos(a) * d, 50.2, np.sin(a) * d]); tg = np.array([132, 49.2, 0]); fov = 0.5; dk = 6
    elif kind == 'roof_cu':
        cam = np.array([134.6, 49.6, 1.4]); tg = np.array([132, 49.3, 0]); fov = 0.36; dk = 12
    elif kind == 'roof_low':
        cam = np.array([134.2, 48.6, 3.0]); tg = np.array([132, 49.4, 0]); fov = 0.66; dk = 4
    elif kind == 'final_crane':
        cam = np.array([136 - 6 * u, 50 + 10 * u, 8 + 6 * u]); tg = np.array([126, 50 + 4 * u, 0]); fov = 0.58
    elif kind == 'final_wide':
        cam = np.array([146, 55, 16]); tg = np.array([126, 50, 0]); fov = 0.66
    elif kind == 'final_cu':
        cam = np.array([133.6, 49.5, 1.1]); tg = np.array([132, 49.4, 0]); fov = 0.4; dk = 10
    elif kind == 'outro_wide':
        cam = np.array([165, 58, 26]); tg = np.array([105, 42, 0]); fov = 0.7
    elif kind == 'outro_sunset':
        cam = np.array([137, 51, 7]); tg = np.array([95, 40, 0]); fov = 0.62
    cam = cam + hh; tg = tg + hh * 0.5
    if cam[1] < SL.ground(cam[0], cam[2]) + 0.25: cam[1] = SL.ground(cam[0], cam[2]) + 0.25
    CAM[i] = cam; TGT[i] = tg; FOV[i] = fov; DOFK[i] = dk; ROLL[i] = roll; SHOT[i] = k
for i in range(NF): make_cam(i)

# ================================================================ sprites + lights
prng = np.random.default_rng(99); NP_ = 150
PET = dict(x=prng.uniform(-20, 20, NP_), y=prng.uniform(0, 10, NP_), z=prng.uniform(-20, 20, NP_), v=prng.uniform(0.25, 0.6, NP_), ph=prng.uniform(0, 6.28, NP_), sz=prng.uniform(0.035, 0.07, NP_), w=prng.uniform(0.3, 1.0, NP_), red=prng.random(NP_) < 0.35)
MOTE = dict(x=prng.uniform(-16, 16, 36), y=prng.uniform(0.2, 8, 36), z=prng.uniform(-16, 16, 36), ph=prng.uniform(0, 6.28, 36), sz=prng.uniform(0.04, 0.09, 36))
TIPH = []
def sprites(i, root, cam, on, tip, t):
    out = []; GRP = os.environ.get('SPRG', 'all'); cx, cy, cz = root; indoor = (140 < cx < 215 and abs(cz) < 18 and cy < 40)
    if not indoor and GRP in ('all','petal'):
        for k in range(NP_):
            x = (PET['x'][k] + 0.5 * t + 0.5 * np.sin(0.7 * t + PET['ph'][k]) + 20) % 40 - 20
            z = (PET['z'][k] + 0.2 * t + 0.5 * np.cos(0.55 * t + PET['ph'][k]) + 20) % 40 - 20
            y = (PET['y'][k] - PET['v'][k] * t) % 10.0
            col = (0.85, 0.12, 0.16) if PET['red'][k] else (0.98, 0.96, 0.9)
            out.append([cx + x, cy + y, cz + z, PET['sz'][k], *col, 0.9, 2, PET['ph'][k] + t * (0.7 + PET['w'][k]), PET['w'][k], 1.0])
    if GRP in ('all','mote'):
      for k in range(36):
        a = MOTE['ph'][k]; col = (1.0, 0.72, 0.32) if k % 3 else (0.7, 0.5, 1.0)
        out.append([cx + MOTE['x'][k] + 1.2 * np.sin(0.3 * t + a), cy + MOTE['y'][k] + 0.4 * np.sin(0.4 * t + a * 2), cz + MOTE['z'][k] + 1.2 * np.cos(0.25 * t + a), MOTE['sz'][k] * 0.5, *col, 0.25 + 0.15 * np.sin(1.3 * t + a), 1, a, 0.6, 0])
    if GRP in ('all','flame'):
     for (x, y, z, sc) in FLAMES:
        if abs(x - cx) > 70 or abs(z - cz) > 70: continue
        fl = 0.5 + 0.5 * np.sin(t * 11.0 + x * 3 + z)
        out.append([x, y, z, 0.10 * sc, 1.0, 0.55, 0.18, 0.95, 5, 0.0, (t * 1.3 + x) % 1.0, 0])
        
    if on['wand'] and tip is not None and GRP in ('all','wand'):
        mg = 1.0
        TIPH.append(tip.copy()); TIPH[:] = TIPH[-24:]
        for j, pt in enumerate(TIPH[::-1]):
            f = 1 - j / 24.0; out.append([pt[0], pt[1], pt[2], 0.012 + 0.02 * f, 0.8, 0.55, 1.0, 0.35 * f, 1, j * 0.7, 0.5, 0])
        out.append([tip[0], tip[1], tip[2], 0.075 * (0.85 + 0.15 * np.sin(t * 18)), 1.0, 0.85, 1.0, 0.55, 1, t * 0.5, 0, 0])
        for rr in range(2):
            u = ((BP[i] * 0.5 + rr * 0.5) % 1.0); out.append([tip[0], tip[1], tip[2], 0.06 + 0.20 * u, 0.75, 0.5, 1.0, 0.22 * (1 - u), 3, 0, 0, 0])
        for k in range(30):
            a = k * 0.83 + t * 2.2; h = (t * 0.4 + k / 30.0) % 1.0; r = 0.8 * (1 - 0.3 * h)
            out.append([cx + r * np.cos(a), cy + 0.1 + 2.0 * h, cz + r * np.sin(a), 0.018 + 0.012 * (k % 3), 0.9, 0.65, 1.0, 0.5 * np.sin(np.pi * h), 1, a, 0.4, 0])
    else: TIPH.clear()
    return np.array(out, np.float32).reshape(-1, 12)
def light_list(root, t, cam):
    L = []
    for d in LIGHTS:
        p = np.array(d['p']); dist = np.linalg.norm(p - root)
        if dist > 75: continue
        fl = 1 + 0.10 * np.sin(t * 9.0 + d['ph']) + 0.06 * np.sin(t * 23.0 + d['ph'] * 2)
        L.append((dist, [p[0], p[1], p[2], d['c'][0] * d['k'] * fl, d['c'][1] * d['k'] * fl, d['c'][2] * d['k'] * fl, d['r'], 0.0]))
    L.sort(key=lambda x: x[0]); return [l[1] for l in L[:16]]

# ================================================================ frame writer
def sky_params(t):
    if t < 100: return dict(skyb=float(ss(t, 8, 100)), skyA=0, skyB=1, el=np.radians(16 - 6 * ss(t, 0, 100)), warm=float(ss(t, 8, 100)))
    if t < 180: return dict(skyb=float(ss(t, 100, 180)), skyA=1, skyB=2, el=np.radians(10 - 6 * ss(t, 100, 180)), warm=1 + float(ss(t, 100, 180)))
    return dict(skyb=1.0, skyA=2, skyB=-1, el=np.radians(4 - 2.6 * ss(t, 180, 241)), warm=2.0)
def run(emit=None, outdir='/tmp/work/out', suffix=''):
    global LIGHTS, FLAMES
    W = World(); S = SL.build_scene(W); LIGHTS = S['lights']; FLAMES = S['flames']
    sk2, objs = __import__('char').load_character(W)
    st = W.write(outdir, S['nslots']); print(st)
    frames_to = list(range(NF)) if emit is None else sorted(emit)
    def gen():
        dyn = None; last = -999
        for fi in frames_to:
            if dyn is None or fi != last + 1:
                dyn = Dyn(); TIPH.clear(); start = max(0, fi - 30) if emit is not None else fi
                for j in range(start, fi): step(j, dyn)
            last = fi; yield frame(fi, dyn)
    def step(i, dyn):
        ctrl = controls(i); yrate = ((((YAW[i] + ctrl['yaw_add'] - (YAW[i - 1] if i else YAW[i])) + np.pi) % (2 * np.pi)) - np.pi) * FPS if i else 0.0
        if i in JF: dyn.P = []; dyn.R = []; dyn.th[:] = 0; dyn.om[:] = 0
        if i: dyn.step(np.array([PX[i], PY[i], PZ[i]]), yrate)
        B, Rw, Pw, root = solve(i, ctrl, dyn, CAM[i]); dyn.push(Pw, Rw); return B, Rw, Pw, root, ctrl
    def frame(i, dyn):
        B, Rw, Pw, root, ctrl = step(i, dyn); t = tt[i]; on = props_on(t); pm = prop_mats(i, Rw, Pw, on, t); tip = pm.pop('_tip', None)
        extra = dyn_extra(t, pm, on); sp = sky_params(t); cam = CAM[i]
        indoor = (140 < root[0] < 215 and abs(root[2]) < 18 and root[1] < 40)
        lights = light_list(root, t, cam)
        # character key / fill / rim
        fw = unit(TGT[i] - cam); rt = unit(np.cross(fw, [0, 1, 0])); up = np.cross(rt, fw)
        key_p = cam + rt * 0.35 + up * 0.15 + fw * 0.6
        lights.append([key_p[0], key_p[1], key_p[2], 13.0 if indoor else 9.0, 10.5 if indoor else 7.2, 7.6 if indoor else 5.4, 5.5, 0])
        fill_p = cam - rt * 0.7 + up * 0.2 + fw * 0.4
        lights.append([fill_p[0], fill_p[1], fill_p[2], 1.0, 1.4, 2.2, 6.0, 0])
        rim_p = root - fdir(YAW[i]) * 1.2 + np.array([0, 1.9, 0])
        lights.append([rim_p[0], rim_p[1], rim_p[2], 7.0, 4.4, 2.8, 3.6, 0])
        if indoor: lights.append([185.0, 14.5, 0.0, 26.0, 18.0, 10.0, 15.0, 0])
        fade = float(ss(t, 0.0, 1.0) * (1 - ss(t, 239.0, 241.0)))
        focus = float(np.linalg.norm(cam - (root + np.array([0, 1.2, 0]))))
        w1 = min(sp['warm'], 1.0); w2 = max(sp['warm'] - 1.0, 0.0)
        sun_col = np.array([1.55, 1.12, 0.80]) * (1 - w1) + np.array([1.85, 1.05, 0.52]) * w1
        sun_col = sun_col * (1 - w2) + np.array([1.95, 0.62, 0.28]) * w2
        amb = np.array([0.17, 0.21, 0.33]) * (1 - 0.30 * w1) + np.array([0.12, 0.07, 0.11]) * (w1 * 0.5 + w2 * 0.3)
        ambk = np.array([1.05, 0.98, 1.0]) if indoor else np.ones(3)
        h = np.zeros(64, np.float32)
        fwd = unit(TGT[i] - cam); up = np.array([0, 1.0, 0])
        if ROLL[i]:
            r = np.cross(fwd, up); r /= np.linalg.norm(r); up = up * np.cos(ROLL[i]) + r * np.sin(ROLL[i])
        h[0:3] = cam; h[3:6] = fwd; h[6:9] = up; h[9] = FOV[i]; h[10] = focus; h[11] = DOFK[i]
        h[12:15] = SL.sun_dir_el(sp['el']); h[15:18] = sun_col; h[18:21] = amb; h[21:24] = amb * np.array([1.0, 0.82, 0.78])
        h[24] = 1.12 if indoor else 0.92; h[25] = 0.42 + 0.08 * w2; h[26] = 1.08; h[27] = 0.24; h[28] = fade; h[29] = 0.010; h[30] = t
        h[31] = 0.0005 if indoor else 0.0020; h[32:35] = [root[0], root[1] + 1.0, root[2]]; h[35] = 26.0 if indoor else 55.0; h[36] = 0.4; h[37] = 1.06; h[38:41] = [1.0 + 0.02 * w1, 1.0, 1.0 - 0.03 * w1]
        h[42] = 0.0; h[43] = min(len(lights), 24); h[44] = sp['skyb']; h[45:48] = ambk; h[48] = S['sky'][sp['skyA']] if sp['skyA'] >= 0 else -1; h[49] = S['sky'][sp['skyB']] if sp['skyB'] >= 0 else -1
        h[50] = 1.0; h[51] = 1.9 if indoor else 0.55; h[52] = S['detail']
        spr = np.zeros((0, 12), np.float32)
        body = np.concatenate([B, extra], 0).astype(np.float32)
        return h, body, spr, np.array(lights, np.float32).reshape(-1)
    def writer():
        offs = []; pos = 0
        with open(outdir + '/frames%s.bin' % suffix, 'wb') as f:
            for h, b, sp, lg in gen():
                offs.append(pos); h = np.asarray(h, np.float32).copy(); h[41] = len(sp); d = h.tobytes() + b.tobytes() + sp.reshape(-1).tobytes() + lg.tobytes(); f.write(d); pos += len(d)
        np.array(offs, np.uint64).tofile(outdir + '/idx%s.bin' % suffix)
    t0 = time.time(); writer(); print('frames written', len(frames_to), '%.1fs' % (time.time() - t0))
if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'test':
        run(emit=[int(float(x) * FPS) for x in sys.argv[2:]], suffix='_t')
    else: run()
