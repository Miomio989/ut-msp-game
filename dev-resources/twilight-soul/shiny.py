"""Ethereal Day — performance, face, secondary dynamics, camera direction, frame stream writer."""
import numpy as np, pickle, sys, time, json
from worldlib import *
from hdrlib import make_hdr
import scene_a as scene

FPS = 24; DUR = 241.0; NF = int(DUR * FPS); S = 0.72
b_, m_ = pickle.load(open('/tmp/work/meiko.pkl', 'rb'))
sk = Skeleton(b_, True); sk.rest *= S; sk.local_off *= S
N = sk.n; ix = sk.idx; par = sk.parent; loff = sk.local_off
AU = np.load('/tmp/work/audio_feat.npz'); beats = AU['beats']; per = float(np.median(np.diff(beats)))
tt = np.arange(NF) / FPS
def bpos(t):
    t = np.asarray(t, float); b = np.interp(t, beats, np.arange(len(beats)))
    b = np.where(t < beats[0], (t - beats[0]) / per, b); return np.where(t > beats[-1], len(beats) - 1 + (t - beats[-1]) / per, b)
def tbeat(b):
    b = np.asarray(b, float); t = np.interp(b, np.arange(len(beats)), beats)
    t = np.where(b < 0, beats[0] + b * per, t); return np.where(b > len(beats) - 1, beats[-1] + (b - len(beats) + 1) * per, t)
BP = bpos(tt)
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
def bn(side, what):  # 'p' = bones at +X
    nm = 'right' if side == 'p' else 'left'; return ix[what.replace('#', nm)]
ARM = {s: dict(c=bn(s, 'collar #'), sh1=bn(s, 'arm # shoulder 1'), sh2=bn(s, 'arm # shoulder 2'), el=bn(s, 'arm # elbow'), wr=bn(s, 'arm # wrist')) for s in 'pm'}
LEG = {s: dict(th=bn(s, 'leg # thigh'), kn=bn(s, 'leg # knee'), an=bn(s, 'leg # ankle'), to=bn(s, 'leg # toes')) for s in 'pm'}
for s in 'pm': assert np.sign(sk.rest[ARM[s]['wr'], 0]) == SIDE[s], s
FING = {s: [[ix[f'arm {"right" if s=="p" else "left"} finger {k}{c}'] for c in 'abc'] for k in '12345'] for s in 'pm'}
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

# ---------------------------------------------------------------- secondary dynamics set
sec = [i for i, n in enumerate(sk.names) if any(k in n for k in ('hair ', 'skirt', 'feathers', 'ribbon', 'breast')) and 'unused' not in n]
def grp(n):
    if 'feathers' in n: return (3.2, 0.30, 1.1)
    if 'skirt' in n: return (3.0, 0.42, 0.85)
    if 'ribbon' in n: return (2.6, 0.35, 1.0)
    if 'breast' in n: return (4.5, 0.5, 0.35)
    return (2.4, 0.33, 0.95)
SP = np.array([grp(sk.names[i]) for i in sec]); Sidx = np.array(sec); Spar = par[Sidx]
dloc = np.zeros((len(sec), 3))
for k, i in enumerate(sec):
    ch = sk.children[i]
    v = np.mean([loff[c] for c in ch], axis=0) if ch else loff[i]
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

HOME = dict(sway=0.0, crouch=0.018, hip_yaw=0.0, tp=0.0, tr=0.0, ty=0.0, hp=0.0, hy=0.0, hr=0.0, look=0.7, yaw_add=0.0, smile=0.35, bright=0.0, rdx=0.0, rdz=0.0)
for s in 'pm':
    HOME.update({'hx' + s: 0.17, 'hy' + s: -0.30, 'hz' + s: 0.03, 'hc' + s: 0.35, 'ht' + s: 0.0, 'hf' + s: 0.0, 'hp' + s: 0.0, 'fx' + s: 0.0, 'fz' + s: 0.0, 'fl' + s: 0.0, 'fy' + s: 0.0})
def hand(s, x, y, z, curl=0.3, tw=0.0, fl=0.0, pole=0.0): return {'hx' + s: x, 'hy' + s: y, 'hz' + s: z, 'hc' + s: curl, 'ht' + s: tw, 'hf' + s: fl, 'hp' + s: pole}
def foot(s, fx=0.0, fz=0.0, lift=0.0, yaw=0.0): return {'fx' + s: fx, 'fz' + s: fz, 'fl' + s: lift, 'fy' + s: yaw}
tri_ = lambda x: 0.5 - 0.5 * np.cos(2 * np.pi * x)
def mv_idle(b, a, o):
    w = np.sin(np.pi * b / 2); c = dict(sway=0.03 * w, tr=-0.03 * w, hr=0.05 * w, look=0.75, hp=-0.02)
    c.update(hand(a, 0.06, -0.04, 0.26, 0.4)); c.update(hand(o, 0.17, -0.30, 0.03, 0.35)); return c
def mv_sway_wave(b, a, o):
    w = np.sin(np.pi * b / 2); sg = SIDE[a]; ph = 2 * np.pi * b / 4
    c = dict(sway=0.05 * w * sg, tr=-0.06 * w * sg, hr=0.08 * w, ty=0.12 * np.sin(np.pi * b / 4), crouch=0.02 + 0.014 * (1 - np.cos(np.pi * b)), smile=0.6, look=0.85)
    c.update(hand(a, 0.30 + 0.09 * np.sin(ph), 0.22 + 0.10 * np.cos(ph), 0.10, 0.1, fl=0.4 * np.sin(ph), pole=0.5)); c.update(hand(o, 0.05, -0.02, 0.27, 0.3))
    c.update(foot(o, 0.0, -0.03, 0.02 * (1 - np.cos(np.pi * b)) * 0.5, 0.15)); return c
def mv_step_touch(b, a, o):
    k = int(b // 2) % 2; u = b % 2; sgn = (1 if k == 0 else -1) * SIDE[a]; e = float(ss(u, 0, 1.0)); lift = 0.06 * np.sin(np.pi * np.clip(u, 0, 1))
    sw = 0.10 * sgn * np.sin(np.pi * b / 2); c = dict(sway=-sw * 0.8, crouch=0.025 + 0.012 * (1 - np.cos(np.pi * b)), tr=sw * 0.8, ty=0.12 * sgn * e, smile=0.55, hr=0.07 * sgn)
    side = a if k == 0 else o
    c.update(foot(side, 0.10 * (1 - abs(1 - 2 * e)) + 0.0, 0.0, lift)); ph = np.pi * b / 2
    c.update(hand(a, 0.28, 0.02 + 0.10 * np.sin(ph), 0.12, 0.2, pole=0.3)); c.update(hand(o, 0.28, 0.02 - 0.10 * np.sin(ph), 0.12, 0.2, pole=0.3)); return c
def mv_heart(b, a, o):
    up = float(ss(b, 0.3, 2.0) * (1 - ss(b, 4.0, 5.5))); ch = float(ss(b, 4.5, 6.0) * (1 - ss(b, 7.0, 8.0)))
    c = dict(hr=0.14 * np.sin(np.pi * b / 2), smile=0.9, look=0.9, crouch=0.02 + 0.015 * tri_(b), tp=0.04 * up, hp=0.05 * ch, sway=0.02 * np.sin(np.pi * b / 2))
    for s in (a, o):
        c.update(hand(s, 0.035, 0.30 * up + 0.00 * ch + 0.02 * (1 - up) , 0.22 + 0.04 * ch, 0.6, tw=0.8 * SIDE[s] * up, pole=0.2))
    c.update(foot(a, 0.02, 0.0, 0.0, 0.0)); return c
def mv_sweep(b, a, o):
    ph = 2 * np.pi * b / 4; sg = SIDE[a]; c = dict(tr=0.10 * np.sin(ph) * sg, ty=0.15 * np.cos(ph) * sg, tp=0.04, crouch=0.03 + 0.012 * tri_(b * 2), sway=0.04 * np.sin(ph) * sg, hr=-0.08 * np.sin(ph) * sg, smile=0.7, look=0.8)
    c.update(hand(a, 0.26 + 0.24 * np.cos(ph), 0.10 + 0.30 * np.sin(ph), 0.12, 0.1, fl=0.3, pole=0.8)); c.update(hand(o, 0.26 + 0.24 * np.cos(ph + np.pi), 0.10 + 0.30 * np.sin(ph + np.pi), 0.12, 0.1, fl=0.3, pole=0.8))
    c.update(foot(a, 0.04 + 0.05 * np.sin(ph), 0.0, 0.03 * max(0, np.sin(ph)))); return c
def mv_point(b, a, o):
    e = float(ss(b, 0.5, 1.7) * (1 - ss(b, 6.0, 7.5))); sg = SIDE[a]
    c = dict(tp=-0.05 * e, hp=-0.14 * e, hr=0.12 * e * sg, sway=0.04 * e * sg, smile=0.85, look=0.85, crouch=0.03 + 0.012 * tri_(b))
    c.update(hand(a, 0.13 + 0.03 * np.sin(2 * np.pi * b / 2), 0.15 + 0.31 * e, 0.10, 0.9, pole=0.6)); c.update(hand(o, 0.26, -0.18 * e - 0.1, 0.0, 0.5, pole=0.0)); c.update(foot(o, 0.02, -0.12 * e, 0.0, 0.1)); return c
def mv_reach(b, a, o):
    e = float(ss(b, 0.3, 1.5) * (1 - ss(b, 6.0, 7.5))); sg = SIDE[a]; pul = 0.04 * np.sin(2 * np.pi * b / 2)
    c = dict(tp=0.16 * e, hp=0.05, smile=0.95, look=1.0, crouch=0.035, hr=0.1 * sg * e, ty=-0.1 * sg * e)
    c.update(hand(a, 0.13, 0.08 + 0.04 * e + pul, 0.20 + 0.30 * e, 0.15, tw=-0.9 * sg * e, fl=0.4 * e, pole=0.1)); c.update(hand(o, 0.19, -0.04 * e - 0.1, 0.12 + 0.1 * e, 0.3))
    c.update(foot(a, 0.02, 0.10 * e, 0.0, 0.0)); return c
def mv_spin(b, a, o):
    e = float(ss(b, 1.0, 4.0)); sgn = SIDE[a]; hold = float(ss(b, 0.0, 1.0) * (1 - ss(b, 4.0, 4.6)))
    c = dict(yaw_add=(-2 * np.pi * e * sgn if b < 4.0 else 0.0), crouch=0.03 + 0.03 * np.sin(np.pi * np.clip(b / 4, 0, 1)) , tr=0.0, smile=0.9, look=0.5 * (1 - hold) + 0.3, hp=-0.05)
    up = float(ss(b, 0.4, 1.2) * (1 - ss(b, 4.3, 5.2)))
    for s in (a, o): c.update(hand(s, 0.05, 0.28 * up + (-0.30) * (1 - up), 0.08, 0.4, tw=0.6 * SIDE[s] * up, pole=0.5))
    c.update(foot(o, 0.0, -0.02, 0.17 * float(ss(b, 0.8, 1.4) * (1 - ss(b, 3.8, 4.4))), 0.0))
    c['tp'] = 0.0; return c
MOVES = dict(idle=mv_idle, sway_wave=mv_sway_wave, step_touch=mv_step_touch, heart=mv_heart, sweep=mv_sweep, point=mv_point, reach=mv_reach, spin=mv_spin)
import scene_a as SA
# ================================================================ SHINY MOON timeline / path / controls
import scene_a as SA
INFO = pickle.load(open('/tmp/work/out/info.pkl', 'rb'))
L_STRIDE = 0.80
SEGS = [(0, 26, 'hold', (2.0, 11.0), (2.0, 11.0), 0.0), (26, 36, 'walk', (2.0, 11.0), (0.0, 30.0), None), (36, 50, 'walk', (0.0, 30.0), (0.0, 58.0), None),
        (50, 68, 'hold', (0.0, 58.0), (0.0, 58.0), np.pi), (68, 93, 'walk', (0.0, 58.0), (0.0, 104.0), None), (93, 137, 'hold', (0.0, 160.0), (0.0, 160.0), np.pi),
        (137, 163, 'walk', (0.0, 160.0), (0.0, 205.0), None), (163, 170, 'hold', (0.0, 205.0), (0.0, 205.0), 0.0), (170, 184, 'walk', (0.0, 205.0), (0.0, 232.0), None),
        (184, 200, 'hold', (0.0, 232.0), (0.0, 232.0), np.pi), (200, 216, 'hold', (-3.4, 300.0), (-3.4, 300.0), np.pi), (216, 223, 'walk', (0.0, 343.0), (0.0, 357.0), None),
        (223, 241.5, 'hold', (-64.0, 261.0), (-64.0, 261.0), np.pi)]
JUMPS = [93.0, 200.0, 216.0, 223.0]; JF = [int(round(j * FPS)) for j in JUMPS]
CUTS = [93.0, 137.0, 163.0, 170.0, 184.0, 200.0, 216.0, 223.0, 236.5]
PX = np.zeros(NF); PZ = np.zeros(NF); PY = np.zeros(NF); YAWT = np.zeros(NF); PHI = np.zeros(NF); WB = np.zeros(NF); SEGI = np.zeros(NF, int)
def build_path():
    pg = 0.0
    for k, (t0, t1, kind, a, b, yw) in enumerate(SEGS):
        i0 = int(round(t0 * FPS)); i1 = min(NF, int(round(t1 * FPS))); idx = np.arange(i0, i1); SEGI[idx] = k; a = np.array(a); b = np.array(b)
        if kind == 'hold': PX[idx] = a[0]; PZ[idx] = a[1]; YAWT[idx] = yw; PHI[idx] = pg
        else:
            b0, b1 = float(bpos(t0)), float(bpos(t1)); bb = BP[idx]; p = ss(bb - b0, 0, 1.5) * (1 - ss(bb - b1, -1.5, 0))
            dB = np.diff(np.concatenate([[BP[i0 - 1] if i0 > 0 else bb[0]], bb])); inc = p * dB; Lw = np.linalg.norm(b - a); sc = (Lw / L_STRIDE) / max(inc.sum(), 1e-6)
            cum = np.cumsum(inc * sc); d = (b - a) / Lw; PX[idx] = a[0] + d[0] * cum * L_STRIDE; PZ[idx] = a[1] + d[1] * cum * L_STRIDE; YAWT[idx] = np.arctan2(d[0], d[1]); WB[idx] = p; PHI[idx] = pg + cum; pg += cum[-1]
    for i in range(NF): PY[i] = SA.ground(PX[i], PZ[i])
build_path()
YAW = np.zeros(NF); cur = YAWT[0]
for i in range(NF):
    if i in JF: cur = YAWT[i]
    d = (YAWT[i] - cur + np.pi) % (2 * np.pi) - np.pi; cur += d * (1 - np.exp(-1 / FPS / 0.45)); YAW[i] = cur
CH = ['sweep', 'spin', 'point', 'reach', 'step_touch', 'spin', 'heart', 'sweep', 'point', 'spin', 'reach', 'sway_wave']
CH2 = ['reach', 'sweep', 'heart', 'spin', 'step_touch', 'point', 'spin', 'sway_wave', 'sweep', 'heart', 'point', 'spin']
PLAN = [(0, 26, ['idle']), (50, 68, CH), (93, 137, CH2), (163, 170, ['idle']), (184, 200, CH[::-1]), (200, 216, ['sway_wave', 'idle', 'heart', 'sway_wave']), (223, 236.5, CH), (236.5, 241.5, ['idle', 'heart'])]
def phrase_at(t, b):
    for (t0, t1, lst) in PLAN:
        if t0 <= t < t1:
            b0 = float(bpos(t0)); k = int((b - b0) // 8); return lst[k % len(lst)], (b - b0) % 8, k
    return None, 0.0, 0
def props_on(t):
    return dict(rose=t < 93.2, wand=(96 <= t < 116) or (137 <= t < 200) or (223 <= t < 238.6), fan=116 <= t < 137.5, bottle=200 <= t < 215.9, glass=200 <= t < 215.9)
def controls(i):
    t = tt[i]; b = BP[i]; c = dict(HOME); name, bl, k = phrase_at(t, b)
    if name is not None and WB[i] < 0.01:
        a, o = ('p', 'm') if (k % 2 == 0) else ('m', 'p'); mv = MOVES[name](bl, a, o); env = float(ss(bl, 0, 0.7) * (1 - ss(bl, 7.3, 8.0))) if name != 'idle' else 1.0
        for key, v in mv.items(): c[key] = HOME[key] + (v - HOME[key]) * env
    if WB[i] > 0.001:
        w = WB[i]; ph = PHI[i]
        for s in 'pm':
            par_ = 0 if s == 'p' else 1; sg = SIDE[s]; u = ph % 1
            if (int(np.floor(ph)) + par_) % 2 == 0: z = -L_STRIDE / 2 + L_STRIDE * (0.5 - 0.5 * np.cos(np.pi * u)); lift = 0.085 * np.sin(np.pi * u)
            else: z = L_STRIDE / 2 - L_STRIDE * u; lift = 0.0
            c['fz' + s] = c['fz' + s] * (1 - w) + w * z * 0.9; c['fl' + s] = max(c['fl' + s] * (1 - w), w * lift); c['fx' + s] = -0.01
            c['hz' + s] = 0.03 + np.cos(np.pi * (ph + par_)) * 0.11 * w; c['hy' + s] = -0.30; c['hx' + s] = 0.17
        c['crouch'] = 0.018 + 0.018 * w * (0.5 - 0.5 * np.cos(2 * np.pi * ph)); c['ty'] = 0.10 * w * np.sin(np.pi * ph); c['hip_yaw'] = -0.10 * w * np.sin(np.pi * ph); c['smile'] = 0.7; c['look'] = 0.8
        k0 = SEGS[SEGI[i]][0]; bl2 = b - float(bpos(k0)); kk = int(bl2 // 16); r16 = bl2 % 16
        if kk % 3 == 2 and 2 < r16 < 13 and not (props_on(t)['wand'] or props_on(t)['rose']):
            ww = float(ss(r16, 2.5, 4) * (1 - ss(r16, 11, 12.5))) * w; ph2 = 2 * np.pi * bl2 / 4
            c['hxp'] = 0.17 + ww * (0.12 + 0.07 * np.sin(ph2)); c['hyp'] = -0.30 + ww * (0.50 + 0.06 * np.cos(ph2)); c['hzp'] = 0.03 + ww * 0.10; c['hpp'] = 0.5 * ww; c['hfp'] = 0.4 * ww * np.sin(ph2)
    # ---- bench: sit, sing, stand
    if t < 20.0:
        ws = 1 - float(ss(t, 18.2, 19.9)); c['crouch'] = c['crouch'] * (1 - ws) + (HIP_Y - 0.56) * ws; c['rdz'] = -0.12 * ws; c['tp'] += 0.05 * ws
        for s in 'pm': c['fz' + s] = c['fz' + s] * (1 - ws) + 0.34 * ws; c['fx' + s] = 0.03 * ws
        rs = float(ss(t, 11, 12.5) * (1 - ss(t, 16.5, 18)))   # raise rose to smell it
        c.update(hand('p', 0.06 + 0.04 * (1 - rs), -0.04 + 0.02 * rs, 0.26, 0.5, pole=0.2)); c.update(hand('m', 0.13, -0.10, 0.20, 0.3)) if ws > 0.5 else None
        c['smile'] = 0.5; c['look'] = 0.6 + 0.3 * rs
    # ---- dining: pour + toast + drink  (bottle in 'm' hand, glass in 'p' hand)
    if 200 <= t < 216:
        pr = float(ss(t, 204.6, 205.8) * (1 - ss(t, 208.6, 209.8))); dr = float(ss(t, 211.2, 212.4) * (1 - ss(t, 213.6, 214.8)))
        c.update(hand('p', 0.09 * (1 - dr) + 0.04 * dr, -0.02 * (1 - dr) + 0.25 * dr, 0.34 * (1 - dr) + 0.16 * dr, 0.6, tw=0.0, pole=0.2 + 0.4 * dr))
        c.update(hand('m', 0.20, 0.06 + 0.05 * pr, 0.33, 0.6, pole=0.1)); c['tp'] += 0.04 * pr; c['hp'] += 0.12 * pr + 0.0 * dr; c['look'] = 0.8
    # ---- doors: cast pose
    if 161 <= t < 168.5:
        e = float(ss(t, 161, 162.4) * (1 - ss(t, 167.4, 168.5))); c.update(hand('p', 0.16, 0.20 * e - 0.30 * (1 - e), 0.30 * e + 0.03 * (1 - e), 0.9, pole=0.8)); c['tp'] += 0.03 * e
    return c
# ---------------------------------------------------------------- lip sync / face
voc_db = AU['voc_db']; F1 = AU['F1']; F2 = AU['F2']; midi = AU['midi']; voiced = AU['voiced']
def lipsync():
    o_raw = clip((voc_db + 43.0) / 21.0, 0, 1) ** 1.15; o = np.zeros(NF); cur = 0.0
    for i in range(NF): cur += (o_raw[i] - cur) * (0.62 if o_raw[i] > cur else 0.38); o[i] = cur
    vo = np.where(F1 > 0, clip((F1 - 420) / 480, 0, 1), 0.55); wide = np.where(F2 > 0, clip((F2 - 1600) / 650, -1, 1), 0.0)
    rnd = np.where(F2 > 0, clip((1550 - F2) / 600, 0, 1), 0.0) * (1 - 0.5 * vo)
    return o, vo, wide, rnd
LS = lipsync()
BLINK = [3.1, 6.4, 9.9, 13.2, 16.8, 20.1]; tb = 24.0
while tb < 240: BLINK.append(tb); tb += np.random.default_rng(int(tb * 10)).uniform(2.6, 5.2)
def blink_amt(t):
    for bt in BLINK:
        d = t - bt
        if 0 <= d < 0.26: return float(np.sin(np.pi * d / 0.26) ** 1.5)
    return 0.0

def wtarget(T, c, s):
    w = c.get('ww' + s, 0.0)
    return T if w <= 0 else T * (1 - w) + np.asarray(c['wt' + s]) * w
# ---------------------------------------------------------------- pose solver
def solve(i, ctrl, dyn, cam):
    c = ctrl; t = tt[i]; yaw = YAW[i] + c['yaw_add']; R0 = rot_y(yaw); root = np.array([PX[i], PY[i], PZ[i]]) + R0 @ np.array([c['rdx'], 0, c['rdz']])
    Rl = np.tile(np.eye(3), (N, 1, 1)); Tl = np.zeros((N, 3)); Rl[0] = R0
    pel = ix['root hips']; Tl[pel] = [c['sway'], -c['crouch'] + 0.006 * np.sin(2 * np.pi * BP[i]), 0.0]
    Rl[pel] = rot_y(c['hip_yaw']) @ rot_z(-0.9 * c['sway'])
    # head look-at camera (world) -> relative yaw/pitch
    hp_w = root + np.array([0, 1.5, 0]); v = cam - hp_w; ya = np.arctan2(v[0], v[2]); ypr = (ya - yaw + np.pi) % (2 * np.pi) - np.pi
    lk = c['look'] * clip(0.0 + ((abs(ypr) < 2.0) * 1.0), 0, 1); pit = np.arctan2(-(v[1]), np.hypot(v[0], v[2]))
    hy = c['hy'] + lk * clip(ypr - c['ty'] * 0.6, -0.9, 0.9) * 0.8; hpit = c['hp'] + lk * clip(pit, -0.35, 0.35) * 0.6
    brt = 0.012 * np.sin(2 * np.pi * (tt[i] / 3.6))
    for k, (nm, sh) in enumerate([('spine lower', 0.28), ('spine middle', 0.34), ('spine upper', 0.38)]):
        Rl[ix[nm]] = rot_y(c['ty'] * sh) @ rot_x((c['tp'] + brt) * sh) @ rot_z(c['tr'] * sh)
    Rl[ix['head neck lower']] = rot_y(hy * 0.4) @ rot_x(hpit * 0.4) @ rot_z(c['hr'] * 0.4); Rl[ix['head neck upper']] = rot_y(hy * 0.6) @ rot_x(hpit * 0.6) @ rot_z(c['hr'] * 0.6)
    for s in 'pm':
        sg = SIDE[s]; lift = 0.28 * clip((c['hy' + s] + 0.1) / 0.35, -0.3, 1.0); Rl[ARM[s]['sh1']] = rot_z(sg * lift)
    # secondary
    th = dyn.th; Rl[Sidx] = rod(th)
    # face
    o, vo, wide, rnd = LS[0][i], LS[1][i], LS[2][i], LS[3][i]; jaw = 0.025 + 0.27 * o * (0.5 + 0.5 * vo) + 0.03 * c['smile'] * 0.0
    Rj = rot_x(jaw); Rl[JAW] = Rj
    for l in LLIP: Rl[l] = rot_x(jaw * 0.55); Tl[l] += (Rj - np.eye(3)) @ (sk.rest[l] - sk.rest[JAW]) + np.array([0, 0, 0.003 * rnd[()] * o if False else 0.0025 * rnd * o])
    for l in ULIP: Tl[l] += np.array([0, 0.0012 * o, 0.0018 * rnd * o])
    for s in 'pm':
        sg = SIDE[s]; Tl[CORN[s]] += np.array([sg * (0.0055 * wide * o + 0.003 * c['smile'] - 0.0045 * rnd * o), 0.0032 * c['smile'] + 0.002 * max(wide, 0) * o - 0.0015 * o, 0.0035 * rnd * o])
    bl = blink_amt(t) + 0.25 * c['smile'] * (1 if c['smile'] > 0.8 else 0)
    for l in UPLID: Rl[l] = rot_x(0.55 * bl)
    for l in LOLID: Rl[l] = rot_x(-0.18 * bl)
    rb = 0.004 * (1 if midi[i] > 74 else 0) + 0.003 * c['smile']
    for l in BROWS: Tl[l] += np.array([0, rb, 0])
    # fingers (curl) set before pass 1 (they do not affect IK)
    for s in 'pm':
        sg = SIDE[s]; cu = c['hc' + s]
        for k, chain in enumerate(FING[s]):
            mult = (0.35, 0.5, 0.4) if k == 0 else (0.75, 1.0, 0.9); ex = 0.0
            if k == 1 and c['hp' + s] > 0.7: ex = -cu * 0.95   # pointing finger extended
            for j, bi in enumerate(chain): Rl[bi] = rot_z(-sg * (cu + ex + 0.0) * mult[j] * 1.1)
    Rw, Pw = fk2(Rl, Tl, root)
    for s in 'pm':
        sg = SIDE[s]; a = ARM[s]; A = Pw[a['sh2']]; chest = Rw[ix['spine upper']]; P4 = Pw[ix['spine upper']]
        pole_l = unit((1 - c['hp' + s]) * np.array([sg * 0.55, -0.75, -0.45]) + c['hp' + s] * np.array([sg * 0.85, 0.35, -0.25]))
        T = P4 + chest @ np.array([sg * c['hx' + s], c['hy' + s], c['hz' + s]]); T = wtarget(T, c, s); Ru, Rlw = two_bone(A, T, a['l1'], a['l2'], chest @ pole_l, a['d10'], a['d20'], np.array([0, 0, -1.0]))
        Rl[a['sh2']] = Rw[a['sh1']].T @ Ru; Rl[a['el']] = Ru.T @ Rlw
        Rl[a['wr']] = rot_x(c['ht' + s]) @ rot_z(sg * -c['hf' + s] * 0.8) @ rot_y(0.0)
        lg = LEG[s]; H = Pw[lg['th']]; fy = sg * (0.14 + c['fy' + s]); lat = sg * (abs(ANK_X) + c['fx' + s])
        tgt = root + R0 @ np.array([lat, 0.0, ANK_Z + c['fz' + s]]); tgt[1] = SA.ground(tgt[0], tgt[2]) + ANK_Y + c['fl' + s]; pole_w = R0 @ unit(np.array([sg * 0.18, 0, 1.0]))
        Ru, Rlw = two_bone(H, tgt, lg['l1'], lg['l2'], pole_w, lg['d10'], lg['d20'], np.array([0, 0, 1.0]))
        Rl[lg['th']] = Rw[par[lg['th']]].T @ Ru; Rl[lg['kn']] = Ru.T @ Rlw
        Rfoot = rot_y(yaw + fy) @ rot_x(-0.25 * clip(c['fl' + s] / 0.1, 0, 1.6)); Rl[lg['an']] = Rlw.T @ Rfoot; Rl[lg['to']] = rot_x(0.35 * clip(c['fl' + s] / 0.1, 0, 1.5))
    Rw, Pw = fk2(Rl, Tl, root)
    return sk.skin(Rw, Pw), Rw, Pw, root

# ================================================================ camera, props, VFX, writer
rng = np.random.default_rng(23)
CPOS = np.stack([PX, PY, PZ], 1)
def fdir(y): return np.array([np.sin(y), 0, np.cos(y)])
CAM = np.zeros((NF, 3)); TGT = np.zeros((NF, 3)); FOV = np.full(NF, 0.6); DOFK = np.zeros(NF); ROLL = np.zeros(NF); SHOT = np.zeros(NF, int)
MOON = SA.moon_dir()
def make_shot(i0, i1, kind, ang, sgn):
    for i in range(i0, i1):
        u = (i - i0) / max(i1 - i0 - 1, 1); c = CPOS[i]; y = YAW[i]; roll = 0.0; dk = 6.0; fov = 0.6; face = y
        if kind == 'aerial_a': cam = np.array([-150 + 80 * u, 48 + 12 * u, -95 + 70 * u]); tg = np.array([0, 78 + 6 * u, 270.0]); fov = 0.72; dk = 0
        elif kind == 'moon_low': cam = np.array([16 - 10 * u, 9.5, 66.0 + 10 * u]); tg = np.array([34.0 - 4 * u, 130 + 14 * u, 330.0]); fov = 0.62; dk = 0
        elif kind == 'grove_reveal': cam = np.array([8.0 - 4.5 * u, 3.2 - 1.5 * u, -5.5 + 4 * u]); tg = np.array([2.0, 1.15 + 0.1 * u, 11.0]); fov = 0.62 - 0.1 * u; dk = 5
        elif kind == 'front_mid': a = face + ang; d = 3.4 - 0.5 * u; cam = c + np.array([np.sin(a) * d, 1.25 + 0.1 * u, np.cos(a) * d]); tg = c + np.array([0, 1.05, 0]); fov = 0.62; dk = 5
        elif kind == 'front_close': a = face + ang * 0.5; d = 1.7 - 0.25 * u; cam = c + np.array([np.sin(a) * d, 1.42, np.cos(a) * d]); tg = c + np.array([0, 1.38, 0]); fov = 0.36; dk = 13
        elif kind == 'low_hero': a = face + ang; d = 3.0 - 0.4 * u; cam = c + np.array([np.sin(a) * d, 0.7, np.cos(a) * d]); tg = c + np.array([0, 1.25 + 0.1 * u, 0]); fov = 0.72; dk = 4
        elif kind == 'orbit': a = face + ang + sgn * (0.2 + 1.35 * u); d = 3.5; cam = c + np.array([np.sin(a) * d, 1.2 + 0.25 * u, np.cos(a) * d]); tg = c + np.array([0, 1.1, 0]); fov = 0.56; dk = 6
        elif kind == 'dutch': a = face + ang; d = 3.0; cam = c + np.array([np.sin(a) * d, 0.9, np.cos(a) * d]); tg = c + np.array([0, 1.1, 0]); fov = 0.55; roll = sgn * 0.16; dk = 6
        elif kind == 'wide_crane': a = face + ang; d = 8.5; cam = c + np.array([np.sin(a) * d, 1.5 + 6.0 * u, np.cos(a) * d]); tg = c + np.array([0, 1.0 + 1.2 * u, 0]); fov = 0.74; dk = 2
        elif kind == 'behind': a = face + np.pi + ang * 0.4; d = 3.1 + 0.3 * u; cam = c + np.array([np.sin(a) * d, 1.55, np.cos(a) * d]); tg = c + fdir(face) * 30 + np.array([0, 3.5 + 3 * u, 0]); fov = 0.6; dk = 5
        elif kind == 'side_dolly': a = face + sgn * 1.45; d = 3.3; cam = c + np.array([np.sin(a) * d, 1.3, np.cos(a) * d]) + fdir(face) * (-0.6 + 1.2 * u); tg = c + np.array([0, 1.1, 0]); fov = 0.58; dk = 5
        elif kind == 'track_front': d = 3.8; cam = c + fdir(YAW[i]) * d + np.array([sgn * 0.5, 1.25, 0]); tg = c + np.array([0, 1.15, 0]); fov = 0.6; dk = 6
        elif kind == 'track_side': a = face + sgn * 1.5; d = 3.0 + 0.5 * u; cam = c + np.array([np.sin(a) * d, 1.1, np.cos(a) * d]) + fdir(face) * 0.4; tg = c + fdir(face) * 0.6 + np.array([0, 1.1, 0]); fov = 0.6; dk = 5
        elif kind == 'track_back_low': d = 2.6; cam = c - fdir(YAW[i]) * d + np.array([sgn * 0.6, 0.45, 0]); tg = c + fdir(face) * 12 + np.array([0, 3.0, 0]); fov = 0.7; dk = 3
        elif kind == 'crane_follow': a = face + np.pi + sgn * 0.5; d = 5.0; cam = c + np.array([np.sin(a) * d, 2.0 + 3.5 * u, np.cos(a) * d]); tg = c + fdir(face) * 6 + np.array([0, 1.2, 0]); fov = 0.66; dk = 3
        elif kind == 'door_wide': cam = np.array([5.0 - 2 * u, 9.6 + 0.5 * u, 187.0 + 5 * u]); tg = np.array([0.0, 16.0, 214.0]); fov = 0.85; dk = 2
        elif kind == 'door_hero': cam = np.array([-3.0 + 1.5 * u, 8.6, 200.5]); tg = np.array([0.0, 11.5, 206.0]); fov = 0.62; dk = 4
        elif kind == 'foyer_shaft': cam = np.array([6.5, 11.2, 224.0 + 4 * u]); tg = np.array([0.0, 11.5 + 1.5 * u, 214.0]); fov = 0.75; dk = 3
        elif kind == 'balcony_in': cam = np.array([2.0, 11.4, 337.0 + 5 * u]); tg = np.array([0.0, 12.0, 352.0]); fov = 0.7; dk = 3
        elif kind == 'balcony_out': cam = np.array([-4.0 + 2 * u, 11.2, 362.0]); tg = np.array([0.0, 11.3, 352.0]); fov = 0.7; dk = 3
        elif kind == 'final': cam = c + np.array([-3.0 * u + 1.0, 1.7 + 9.0 * u, 3.8 + 16 * u]); tg = c + np.array([0, 1.4 + 6 * u, -30.0]); fov = 0.6 + 0.12 * u; dk = 3
        if cam[1] < SA.ground(cam[0], cam[2]) + 0.3: cam[1] = SA.ground(cam[0], cam[2]) + 0.3
        CAM[i] = cam; TGT[i] = tg; FOV[i] = fov; DOFK[i] = dk; ROLL[i] = roll
def plan_shots():
    sh = [(0.0, 2.9, 'aerial_a'), (2.9, 5.8, 'moon_low'), (5.8, 8.6, 'grove_reveal')]; t = 8.6; k = 0
    def nb(t, n): b = float(bpos(t)); return float(tbeat(np.ceil(b) + n))
    calm = ['front_mid', 'side_dolly', 'front_close', 'low_hero', 'orbit', 'behind']; hot_k = ['orbit', 'low_hero', 'front_mid', 'front_close', 'dutch', 'wide_crane', 'side_dolly', 'front_mid', 'low_hero']; walk_k = ['track_front', 'track_side', 'track_back_low', 'crane_follow', 'track_front', 'track_side']
    while t < DUR - 0.01:
        seg = SEGS[SEGI[min(NF - 1, int(t * FPS))]]; nxt = min([c for c in CUTS if c > t + 0.9] + [DUR])
        if t >= 236.5: kind = 'final'; t2 = DUR
        elif 163 <= t < 167: kind = 'door_wide'; t2 = min(nxt, 167.0)
        elif 167 <= t < 170: kind = 'door_hero'; t2 = nxt
        elif 216 <= t < 223 and 216 <= t < 219.5: kind = 'balcony_in'; t2 = 219.5
        elif 219.5 <= t < 223: kind = 'balcony_out'; t2 = nxt
        elif seg[2] == 'walk': kind = walk_k[k % 6]; t2 = min(nb(t, 12 if k % 2 == 0 else 8), nxt)
        elif t < 21: kind = calm[k % 4]; t2 = min(nb(t, 8), nxt)
        elif t in (184.0,) or (184 <= t < 190 and k % 5 == 0): kind = 'foyer_shaft'; t2 = min(nb(t, 8), nxt)
        else:
            hot = (50 <= t < 68) or (93 <= t < 137) or (184 <= t < 200) or (223 <= t < 236.5)
            kind = hot_k[k % len(hot_k)] if hot else calm[k % len(calm)]; t2 = min(nb(t, [4, 4, 8, 4, 6, 8][k % 6] if hot else [8, 8, 12][k % 3]), nxt)
        if t2 - t < 1.0: t2 = min(t + 1.0, DUR)
        sh.append((t, t2, kind)); t = t2; k += 1
    return sh
# ---------------------------------------------------------------- props
SEG_ID = SEGI
GRIP = {}
def hand_frame(s, Rw, Pw):
    a = ARM[s]; wr = a['wr']; R = Rw[wr]; f = unit(R @ unit(sk.rest[FING[s][2][0]] - sk.rest[wr])); sv = unit(R @ unit(sk.rest[FING[s][0][0]] - sk.rest[FING[s][3][0]]))
    return Pw[wr], f, sv, unit(np.cross(f, sv))
def basis(Y, ref):
    Y = unit(Y); X = np.cross(Y, ref)
    if np.linalg.norm(X) < 1e-4: X = np.cross(Y, [1, 0, 0])
    X = unit(X); Z = np.cross(X, Y); return np.stack([X, Y, Z], 1)
UPV = np.array([0, 1.0, 0])
def prop_mats(i, Rw, Pw, on, extra, t):
    out = {}
    def put(name, G, p): out[name] = np.concatenate([G, np.asarray(p)[:, None]], 1).reshape(12).astype(np.float32)
    P, f, sv, pn = hand_frame('p', Rw, Pw); Pm, fm, svm, pm = hand_frame('m', Rw, Pw)
    if on['rose']:
        Y = unit(sv * 0.8 + f * 0.55)
        if Y[1] < 0: Y = -Y
        put('rose', basis(Y, pn), P + f * 0.045)
    if on['wand']:
        Y = unit(f * 0.9 + UPV * 0.25); put('wand', basis(Y, pn), P + f * 0.05 - Y * 0.0); out['_tip'] = P + f * 0.05 + Y * 0.43
    if on['fan']:
        Y = unit(UPV * 0.75 + f * 0.45); G = basis(Y, pn) * 0.62; put('fan', G, P + f * 0.05)
    if on['bottle']:
        pr = float(ss(t, 204.6, 205.8) * (1 - ss(t, 208.6, 209.8))); Y = unit(UPV * (1 - pr) + (fdir(YAW[i]) * 0.9 - UPV * 0.6) * pr + svm * 0.0); put('bottle', basis(Y, pm), Pm + fm * 0.04)
    if on['glass']:
        Y = unit(UPV * 0.9 + f * 0.2); put('glass', basis(Y, pn), P + f * 0.04 + UPV * 0.0)
    return out
IDM = np.array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0], np.float32); ZERO = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -100], np.float32)
def dyn_extra(t, props, on):
    K = INFO['nslots'] - 214; out = np.tile(IDM, (K, 1))
    for d in INFO['dyn']:
        s = d['slot'] - 214; nm = d['name']; h = d['hinge']
        if nm.startswith('door_main') or nm.startswith('door_bal'):
            th = np.radians(104) * float(ss(t, 161.0, 167.0) if 'main' in nm else ss(t, 219.0, 222.5)); a = -th if nm.endswith('L') else th; R = rot_y(a); hp = np.array(h); M = np.concatenate([R, (hp - R @ hp)[:, None]], 1); out[s] = M.reshape(12)
        elif nm.startswith('curtain'):
            sx = 1 - 0.8 * float(ss(t, 216.8, 219.4)); hx = h[0]; M = np.array([[sx, 0, 0, hx * (1 - sx)], [0, 1, 0, 0], [0, 0, 1, 0]], np.float32); out[s] = M.reshape(12)
        elif nm in ('rose', 'wand', 'bottle', 'glass', 'fan'): out[s] = props[nm] if nm in props else ZERO
    return out
# ---------------------------------------------------------------- lights + sprites
LIGHTS = INFO['lights']; FLAMES = INFO['flames']; CAND = {(round(c[0], 2), round(c[1] - 0.1, 1), round(c[2], 2)): c[3] for c in INFO['cand']}
def light_list(c, t, cam):
    L = []
    for d in LIGHTS:
        g = d.get('grp'); 
        if g == 'hall' and t < 186.0 + (d['p'][2] - 232) * 0.02: continue
        if g == 'table' and t < 200.5: continue
        p = np.array(d['p']); dist = np.linalg.norm(p - c)
        if dist > d['r'] + 28: continue
        fl = 1 + 0.10 * np.sin(t * 9.0 + d['ph']) + 0.06 * np.sin(t * 23.0 + d['ph'] * 2)
        L.append((dist, [p[0], p[1], p[2], d['c'][0] * d['k'] * fl * 1.7, d['c'][1] * d['k'] * fl * 1.7, d['c'][2] * d['k'] * fl * 1.7, d['r'], 0.0]))
    L.sort(key=lambda x: x[0]); return [l[1] for l in L[:14]]
prng = np.random.default_rng(99); NP_ = 160
PET = dict(x=prng.uniform(-18, 18, NP_), y=prng.uniform(0, 9, NP_), z=prng.uniform(-18, 18, NP_), v=prng.uniform(0.3, 0.7, NP_), ph=prng.uniform(0, 6.28, NP_), sz=prng.uniform(0.04, 0.075, NP_), w=prng.uniform(0.3, 1.0, NP_))
MOTE = dict(x=prng.uniform(-14, 14, 70), y=prng.uniform(0.3, 7, 70), z=prng.uniform(-14, 14, 70), ph=prng.uniform(0, 6.28, 70), sz=prng.uniform(0.05, 0.16, 70), vio=prng.random(70) < 0.35)
TIPH = []
def sprites(i, root, cam, on, tip, t):
    out = []; cx, cy, cz = root; indoor = abs(cx) < 23 and 214 < cz < 366
    if not indoor:
        for k in range(NP_):
            x = (PET['x'][k] + 0.7 * t + 0.6 * np.sin(0.8 * t + PET['ph'][k]) + 18) % 36 - 18; z = (PET['z'][k] + 0.25 * t + 0.6 * np.cos(0.6 * t + PET['ph'][k]) + 18) % 36 - 18; y = (PET['y'][k] - PET['v'][k] * t) % 9.0
            out.append([cx + x, cy + y, cz + z, PET['sz'][k], 0.62, 0.04, 0.09, 1.0, 2, PET['ph'][k] + t * (0.8 + PET['w'][k]), PET['w'][k], 1.0])
    for k in range(70):
        a = MOTE['ph'][k]; col = (0.7, 0.4, 1.0) if MOTE['vio'][k] else (1.0, 0.72, 0.3)
        out.append([cx + MOTE['x'][k] + 1.5 * np.sin(0.3 * t + a), cy + MOTE['y'][k] + 0.5 * np.sin(0.4 * t + a * 2), cz + MOTE['z'][k] + 1.5 * np.cos(0.25 * t + a), MOTE['sz'][k], *col, 0.16 + 0.1 * np.sin(1.3 * t + a), 0, 0, 0, 0])
    for (x, y, z, sc) in FLAMES:     # lamps / chandeliers / candles
        if abs(x - cx) > 70 or abs(z - cz) > 70: continue
        key = (round(x, 2), round(y - 0.1, 1), round(z, 2)); g = None
        for (kx, ky, kz), gg in CAND.items():
            if abs(kx - x) < 0.01 and abs(kz - z) < 0.01 and abs(ky + 0.1 - y) < 0.2: g = gg; break
        if g == 'chand' and t < 186.0: continue
        if g == 'table' and t < 200.5: continue
        fl = 0.5 + 0.5 * np.sin(t * 11.0 + x * 3 + z); size = 0.16 * sc if g is None else (0.075 if g == 'table' else 0.11)
        out.append([x, y, z, size, 1.0, 0.55, 0.18, 0.95, 5, 0.0, (t * 1.3 + x) % 1.0, 0]); out.append([x, y, z, size * 3.2, 1.0, 0.5, 0.15, 0.10 + 0.04 * fl, 0, 0, 0, 0])
    fx, fy, fz = INFO['fountain']
    if abs(cx - fx) < 90 and abs(cz - fz) < 90:
        for k in range(70):
            u = ((t * 0.62 + k / 70.0) % 1.0); a = k * 2.399; r = 0.5 + 2.2 * u * (0.4 + 0.6 * ((k * 7) % 5) / 4.0)
            out.append([fx + r * np.cos(a), fy + 5.5 + 2.6 * u * (1 - u) * 4 * (0.5 + 0.5 * ((k * 3) % 4) / 3.0) - 6.0 * u * u, fz + r * np.sin(a), 0.04, 0.8, 0.9, 1.0, 0.45 * (1 - u), 0, 0, 0, 0])
    mg = 0.0
    if on['wand'] and tip is not None:
        mg = 1.0 if (96 <= t < 116 or 163.5 <= t < 169 or 184 <= t < 192 or 223 <= t < 238) else 0.18
        if t >= 223: mg = 1.0 + 0.6 * float(ss(t, 223, 236))
        TIPH.append(tip.copy()); TIPH[:] = TIPH[-26:]
        for j, pt in enumerate(TIPH[::-1]):
            f = 1 - j / 26.0; out.append([pt[0], pt[1], pt[2], 0.05 + 0.09 * f, 0.75 + 0.25 * (1 - f), 0.45, 1.0, 0.8 * f * min(mg, 1.5), 0, 0, 0, 0])
        out.append([tip[0], tip[1], tip[2], 0.22 * (0.8 + 0.2 * np.sin(t * 20)), 1.0, 0.85, 1.0, 0.9 * min(mg, 1.4) + 0.2, 1, t * 0.5, 0, 0])
        ph = (BP[i] % 1.0); 
        if mg > 0.5:
            for rr in range(2): u = ((BP[i] * 0.5 + rr * 0.5) % 1.0); out.append([tip[0], tip[1], tip[2], 0.15 + 1.4 * u, 0.7, 0.5, 1.0, 0.8 * (1 - u), 3, 0, 0, 0])
            for k in range(36):
                a = k * 0.8 + t * 2.4; h = (t * 0.45 + k / 36.0) % 1.0; r = 0.9 * (1 - 0.35 * h)
                out.append([cx + r * np.cos(a), cy + 0.1 + 2.2 * h, cz + r * np.sin(a), 0.035 + 0.03 * (k % 3), 0.85, 0.6, 1.0, 0.9 * np.sin(np.pi * h), 0, 0, 0, 0])
    else: TIPH.clear()
    if on['rose'] and 50 <= t < 93:
        for k in range(18):
            u = ((t * 0.5 + k / 18.0) % 1.0); a = k * 2.1 + t; out.append([cx + 0.5 * np.cos(a) * (1 + u * 2), cy + 1.3 - 1.2 * u + 0.2 * np.sin(5 * u + k), cz + 0.5 * np.sin(a) * (1 + u * 2), 0.06, 0.7, 0.04, 0.1, 1.0, 2, a * 3, 0.5, 1.0])
    mu = np.array(MOON); ms = cam + mu * 4000.0
    out.append([ms[0], ms[1], ms[2], 520.0, 1.8, 1.7, 1.5, 0.85, 4, 0, 0, 0]); out.append([ms[0], ms[1], ms[2], 1900.0, 0.55, 0.65, 1.0, 0.20 + 0.1 * float(ss(t, 100, 220)), 0, 0, 0, 0])
    return np.array(out, np.float32).reshape(-1, 12)
def sky_params(t):
    b1 = float(ss(t, 8, 125)); b2 = float(ss(t, 125, 232))
    if t < 125: return dict(skyb=b1, skyA=INFO['sky'][0], skyB=INFO['sky'][1], el=np.radians(24 + (11 - 24) * b1), warm=b1)
    return dict(skyb=b2, skyA=INFO['sky'][1], skyB=INFO['sky'][2], el=np.radians(11 + (1.6 - 11) * b2), warm=1 + b2)
def run(emit=None, warm=26, outdir='/tmp/work/out', suffix=''):
    sh = plan_shots(); sh_json = []
    for n, (a, b, kind) in enumerate(sh):
        i0 = int(round(a * FPS)); i1 = min(NF, int(round(b * FPS))); ang = float(rng.choice([-1, 1]) * rng.uniform(0.15, 0.75)); sgn = float(rng.choice([-1, 1]))
        if i1 > i0: make_shot(i0, i1, kind, ang, sgn); SHOT[i0:i1] = n
        sh_json.append(dict(t0=a, t1=b, kind=kind))
    json.dump(sh_json, open(outdir + '/shots.json', 'w'))
    frames_to = list(range(NF)) if emit is None else sorted(emit); todo = []
    def gen():
        dyn = None; last = -999
        for fi in frames_to:
            if dyn is None or fi != last + 1:
                dyn = Dyn(); TIPH.clear(); start = max(0, fi - warm) if emit is not None else fi
                for j in range(start, fi + 0 if emit is not None else fi): step(j, dyn)
            last = fi; yield frame(fi, dyn)
    def step(i, dyn):
        ctrl = controls(i); yrate = ((((YAW[i] + ctrl['yaw_add'] - (YAW[i - 1] if i else YAW[i])) + np.pi) % (2 * np.pi)) - np.pi) * FPS if i else 0.0
        if i in JF: dyn.P = []; dyn.R = []; dyn.th[:] = 0; dyn.om[:] = 0
        if i: dyn.step(np.array([PX[i], PY[i], PZ[i]]), yrate)
        B, Rw, Pw, root = solve(i, ctrl, dyn, CAM[i]); dyn.push(Pw, Rw); return B, Rw, Pw, root, ctrl
    def frame(i, dyn):
        B, Rw, Pw, root, ctrl = step(i, dyn); t = tt[i]; on = props_on(t); pm = prop_mats(i, Rw, Pw, on, None, t); tip = pm.pop('_tip', None)
        extra = dyn_extra(t, pm, on); sp = sky_params(t); warm_ = sp['warm']; cam = CAM[i]
        indoor = abs(cam[0]) < 23.5 and 214 < cam[2] < 366 and cam[1] < 42
        lights = light_list(root, t, cam); fade = float(ss(t, 0.0, 1.2) * (1 - ss(t, 238.2, 241.0)))
        focus = float(np.linalg.norm(cam - (root + np.array([0, 1.3, 0])))) if SHOT[i] > 2 else float(np.linalg.norm(cam - TGT[i])); 
        if SHOT[i] <= 2 and DOFK[i] == 0: focus = 600.0
        sunk = 1.0 - 0.25 * float(ss(t, 150, 240)); w1 = min(warm_, 1.0); w2 = max(warm_ - 1.0, 0.0)
        sun_col = np.array([1.65, 1.45, 1.25]) * (1 - w1) + np.array([1.9, 1.1, 0.55]) * w1; sun_col = sun_col * (1 - w2) + np.array([1.9, 0.62, 0.28]) * w2
        amb = np.array([0.30, 0.35, 0.52]) * 0.9 * (1 - w1 * 0.4) * (1 - w2 * 0.35) + np.array([0.12, 0.06, 0.10]) * (w1 * 0.4 + w2 * 0.5)
        ambk = np.array([0.95, 0.78, 0.72]) if indoor else np.ones(3)
        h = make_hdr(cam, TGT[i], FOV[i], dof=DOFK[i], focus=focus, roll=ROLL[i], t=t, shc=(root[0], root[1] + 1.0, root[2]), shr=24.0 if not indoor else 34.0, fade=fade, bloom=0.42 + 0.1 * w2, expo=0.92 + 0.05 * w1, fog=0.0004 if indoor else 0.0022, sun_el=sp['el'], sun_col=sun_col * sunk, amb=amb, gnd=amb * np.array([1.0, 0.85, 0.8]),
                     nl=len(lights), skyb=sp['skyb'], skyA=sp['skyA'], skyB=sp['skyB'], ambk=ambk, skyexp=1.3, shaft=1.7 if indoor else 0.45, tint=(1.0 + 0.03 * w1, 1.0, 1.0 - 0.04 * w1), rim=0.35, satur=1.10, contrast=1.08)
        spr = sprites(i, root, cam, on, tip, t)
        body = np.concatenate([B, extra], 0).astype(np.float32); h[41] = 0
        return h, body, spr, np.array(lights, np.float32).reshape(-1)
    def writer():
        offs = []; pos = 0
        with open(outdir + '/frames%s.bin' % suffix, 'wb') as f:
            for h, b, sp, lg in gen():
                offs.append(pos); h = np.asarray(h, np.float32).copy(); h[41] = len(sp); d = h.tobytes() + b.tobytes() + sp.reshape(-1).tobytes() + lg.tobytes(); f.write(d); pos += len(d)
        np.array(offs, np.uint64).tofile(outdir + '/idx%s.bin' % suffix)
    t0 = time.time(); writer(); print('frames written', len(frames_to), '%.1fs' % (time.time() - t0))
if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'test': run(emit=[int(float(x) * FPS) for x in sys.argv[2:]], suffix='_t')
    else: run()
