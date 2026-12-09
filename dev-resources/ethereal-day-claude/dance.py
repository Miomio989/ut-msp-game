"""Ethereal Day — performance, face, secondary dynamics, camera direction, frame stream writer."""
import numpy as np, pickle, sys, time, json
from worldlib import *
from hdrlib import make_hdr
import scene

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

# ---------------------------------------------------------------- choreography
L_STRIDE = 0.80
WALKS = [(93.0, 98.8), (138.1, 165.0), (201.0, 233.5)]
YK = [(0, 0), (16.6, 0), (19.9, np.pi), (91.0, np.pi), (93.0, 0), (98.8, 0), (100.3, np.pi), (136.6, np.pi), (138.1, 0), (165.0, 0), (166.5, np.pi), (199.6, np.pi), (201.0, 0), (233.5, 0), (236.5, np.pi), (241.0, np.pi)]
def yaw_base(t):
    for (ta, ya), (tb, yb) in zip(YK[:-1], YK[1:]):
        if ta <= t <= tb: return ya + (yb - ya) * float(ss(t, ta, tb)) if tb > ta else yb
    return YK[-1][1]
# distance walked: integrate eased speed (in steps) so that foot phase == distance / stride
def walk_profile():
    phi = np.zeros(NF); wb = np.zeros(NF); cur = 0.0
    for i in range(NF):
        t = tt[i]; v = 0.0
        for (t0, t1) in WALKS:
            if t0 <= t <= t1:
                b = BP[i]; b0, b1 = bpos(t0), bpos(t1); v = float(ss(b - b0, 0, 1.5) * (1 - ss(b - b1, -1.5, 0))); break
        wb[i] = v; cur += v * (BP[i] - BP[i - 1] if i else 0.0); phi[i] = cur
    return phi, wb
PHI, WB = walk_profile(); ZPOS = PHI * L_STRIDE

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
V1 = ['sway_wave', 'step_touch', 'heart', 'sway_wave', 'step_touch', 'sweep', 'heart', 'reach']
CH = ['sweep', 'spin', 'point', 'reach', 'step_touch', 'spin', 'heart', 'sweep', 'point', 'spin', 'reach', 'sway_wave']
CH2 = ['reach', 'sweep', 'heart', 'spin', 'step_touch', 'point', 'spin', 'sway_wave', 'sweep', 'heart', 'point', 'spin']
BR = ['sway_wave', 'heart', 'idle', 'point']
PLAN = [(8.5, 21.3, ['idle']), (21.3, 48.7, V1), (48.7, 91.0, CH), (99.7, 136.6, CH2), (166.5, 199.6, CH[::-1]), (236.5, 241.0, ['idle', 'heart'])]
def phrase_at(t, b):
    for (t0, t1, lst) in PLAN:
        if t0 <= t < t1:
            b0 = float(bpos(t0)); k = int((b - b0) // 8); return lst[k % len(lst)], (b - b0) % 8, k
    return None, 0.0, 0
def controls(i):
    t = tt[i]; b = BP[i]; c = dict(HOME)
    name, bl, k = phrase_at(t, b)
    if name is not None and WB[i] < 0.01:
        a, o = ('p', 'm') if (k % 2 == 0) else ('m', 'p')
        mv = MOVES[name](bl, a, o); env = float(ss(bl, 0, 0.7) * (1 - ss(bl, 7.3, 8.0))) if name != 'idle' else 1.0
        for key, v in mv.items(): c[key] = HOME[key] + (v - HOME[key]) * env
    # walking overlay
    if WB[i] > 0.001:
        w = WB[i]; ph = PHI[i]; sw = ss(0, 0, 1)
        k2 = int(ph // 1); u = ph % 1
        for s in 'pm':
            par_ = 0 if s == 'p' else 1; sg = SIDE[s]
            if (int(np.floor(ph)) + par_) % 2 == 0: z = -L_STRIDE / 2 + L_STRIDE * (0.5 - 0.5 * np.cos(np.pi * u)); lift = 0.085 * np.sin(np.pi * u)
            else: z = L_STRIDE / 2 - L_STRIDE * u; lift = 0.0
            c['fz' + s] = c['fz' + s] * (1 - w) + w * z * 0.9; c['fl' + s] = max(c['fl' + s] * (1 - w), w * lift); c['fx' + s] = -0.01
            swing = np.cos(np.pi * (ph + par_)) * 0.11 * w
            c['hz' + s] = 0.03 + swing; c['hy' + s] = -0.30; c['hx' + s] = 0.17
        c['crouch'] = 0.018 + 0.018 * w * (0.5 - 0.5 * np.cos(2 * np.pi * ph)); c['ty'] = 0.10 * w * np.sin(np.pi * ph); c['hip_yaw'] = -0.10 * w * np.sin(np.pi * ph)
        c['smile'] = 0.7; c['look'] = 0.8
        t_in = (b - float(bpos(WALKS[0][0])))
        for (t0, t1) in WALKS:
            if t0 <= t <= t1:
                bl = (b - float(bpos(t0))); kk = int(bl // 16)
                if kk % 3 == 2 and bl > 3:  # waving hand phrase while walking
                    ww = float(ss(bl % 16, 0.5, 2) * (1 - ss(bl % 16, 11, 13))) * w; sp_ = 'p' if (kk // 3) % 2 == 0 else 'm'; ph2 = 2 * np.pi * bl / 4
                    c['hx' + sp_] = 0.17 + ww * (0.12 + 0.07 * np.sin(ph2)); c['hy' + sp_] = -0.30 + ww * (0.50 + 0.06 * np.cos(ph2)); c['hz' + sp_] = 0.03 + ww * 0.10; c['hp' + sp_] = 0.5 * ww; c['hf' + sp_] = 0.4 * ww * np.sin(ph2)
                if kk % 3 == 1 and bl % 16 > 6 and bl % 16 < 12:
                    ww = float(ss(bl % 16, 6, 7) * (1 - ss(bl % 16, 11, 12))) * w
                    for s in 'pm': c['hx' + s] = 0.17 + ww * (0.03 - 0.14); c['hy' + s] = -0.30 + ww * 0.30; c['hz' + s] = 0.03 + ww * 0.24; c['hc' + s] = 0.6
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

# ---------------------------------------------------------------- camera director
rng = np.random.default_rng(23)
def fdir(y): return np.array([np.sin(y), 0, np.cos(y)])
YAW = np.array([yaw_base(t) for t in tt]); CPOS = np.stack([np.zeros(NF), np.zeros(NF), ZPOS], 1)
CAM = np.zeros((NF, 3)); TGT = np.zeros((NF, 3)); FOV = np.full(NF, 0.6); DOFK = np.zeros(NF); ROLL = np.zeros(NF); SHOT = np.zeros(NF, int); KINDS = []
def make_shot(i0, i1, kind, ang, sgn):
    for i in range(i0, i1):
        u = (i - i0) / max(i1 - i0 - 1, 1); c = CPOS[i]; y = YAW[i]; head = c + np.array([0, 1.2, 0]); roll = 0.0; dk = 6.0; fov = 0.6
        face = y  # facing angle
        if kind == 'front_mid': a = face + ang; d = 3.4 - 0.5 * u; cam = c + np.array([np.sin(a) * d, 1.25 + 0.1 * u, np.cos(a) * d]); tg = c + np.array([0, 1.05, 0]); fov = 0.62; dk = 5
        elif kind == 'front_close': a = face + ang * 0.5; d = 1.7 - 0.25 * u; cam = c + np.array([np.sin(a) * d, 1.42, np.cos(a) * d]); tg = c + np.array([0, 1.38, 0]); fov = 0.36; dk = 13
        elif kind == 'low_hero': a = face + ang; d = 3.0 - 0.4 * u; cam = c + np.array([np.sin(a) * d, 0.7, np.cos(a) * d]); tg = c + np.array([0, 1.25 + 0.1 * u, 0]); fov = 0.72; dk = 4
        elif kind == 'orbit': a = face + ang + sgn * (0.2 + 1.35 * u); d = 3.5; cam = c + np.array([np.sin(a) * d, 1.2 + 0.25 * u, np.cos(a) * d]); tg = c + np.array([0, 1.1, 0]); fov = 0.56; dk = 6
        elif kind == 'dutch': a = face + ang; d = 3.0; cam = c + np.array([np.sin(a) * d, 0.9, np.cos(a) * d]); tg = c + np.array([0, 1.1, 0]); fov = 0.55; roll = sgn * 0.16; dk = 6
        elif kind == 'wide_crane': a = face + ang; d = 9.5; cam = c + np.array([np.sin(a) * d, 1.5 + 9.0 * u, np.cos(a) * d]); tg = c + np.array([0, 1.0 + 1.2 * u, 0]); fov = 0.74; dk = 2
        elif kind == 'behind': a = face + np.pi + ang * 0.4; d = 3.1 + 0.3 * u; cam = c + np.array([np.sin(a) * d, 1.55, np.cos(a) * d]); tg = c + fdir(face) * 30 + np.array([0, 5.5 + 3 * u, 0]); fov = 0.6; dk = 5
        elif kind == 'side_dolly': a = face + sgn * 1.45; d = 3.3; cam = c + np.array([np.sin(a) * d, 1.3, np.cos(a) * d]) + fdir(face) * (-0.6 + 1.2 * u); tg = c + np.array([0, 1.1, 0]); fov = 0.58; dk = 5
        elif kind == 'track_front': d = 3.8; cam = c + fdir(YAW[i]) * d + np.array([sgn * 0.5, 1.25, 0]); tg = c + np.array([0, 1.15, 0]); fov = 0.6; dk = 6
        elif kind == 'track_side': a = face + sgn * 1.5; d = 3.0 + 0.5 * u; cam = c + np.array([np.sin(a) * d, 1.1, np.cos(a) * d]) + fdir(face) * 0.4; tg = c + fdir(face) * 0.6 + np.array([0, 1.1, 0]); fov = 0.6; dk = 5
        elif kind == 'track_back_low': d = 2.6; cam = c - fdir(YAW[i]) * d + np.array([sgn * 0.6, 0.45, 0]); tg = c + fdir(face) * 12 + np.array([0, 4.5, 0]); fov = 0.7; dk = 3
        elif kind == 'crane_follow': a = face + np.pi + sgn * 0.5; d = 6.0; cam = c + np.array([np.sin(a) * d, 2.0 + 5.0 * u, np.cos(a) * d]); tg = c + fdir(face) * 6 + np.array([0, 1.2, 0]); fov = 0.66; dk = 3
        elif kind == 'palace_a': p = np.array(INFO['palace']); cam = np.array([-30 + 40 * u, 95 + 30 * u, 260.0 + 120 * u]) ; tg = p + np.array([0, 140, 0]); fov = 0.42 - 0.04 * u; dk = 0
        elif kind == 'aerial': cam = np.array([-60 + 30 * u, 70 - 45 * u, -75.0 + 22 * u]); tg = np.array([0, 1.0, 5.0]); fov = 0.8 - 0.2 * u; dk = 1.5
        elif kind == 'skyline': cam = np.array([40.0 - 30 * u, 3.0 + 1.5 * u, 12.0]); tg = np.array([-60.0 * u, 30.0 + 20 * u, 300.0]); fov = 0.9; dk = 1
        elif kind == 'rise': cam = np.array([6.0 - 4 * u, 0.9 + 3.2 * u, -17.0 + 4 * u]); tg = np.array([0, 1.4 + 5.0 * u, 6.0 + 20 * u]); fov = 0.78 - 0.14 * u; dk = 3
        elif kind == 'final': a = np.pi + 0.35; d = 4.0 + 17 * u; cam = c + np.array([np.sin(a) * d, 1.4 + 6.5 * u, np.cos(a) * d]); tg = c + np.array([0, 1.2 + 3.0 * u, 0]) + fdir(0) * (0 + 60 * u); fov = 0.6 + 0.08 * u; dk = 3
        CAM[i] = cam; TGT[i] = tg; FOV[i] = fov; DOFK[i] = dk; ROLL[i] = roll
def plan_shots():
    sh = []
    sh += [(0.0, 2.9, 'palace_a'), (2.9, 5.7, 'aerial'), (5.7, 8.5, 'skyline'), (8.5, 13.0, 'rise')]
    t = 13.0
    def nb(t, n): b = float(bpos(t)); return float(tbeat(np.ceil(b) + n))
    kinds_calm = ['behind', 'side_dolly', 'front_mid', 'front_close', 'low_hero', 'orbit']
    kinds_hot = ['orbit', 'low_hero', 'front_mid', 'front_close', 'dutch', 'wide_crane', 'side_dolly', 'front_mid', 'low_hero']
    kinds_walk = ['track_front', 'track_side', 'track_back_low', 'crane_follow', 'track_front', 'track_side']
    last = None; k = 0
    while t < DUR - 0.01:
        in_walk = any(w0 - 0.5 <= t < w1 for w0, w1 in WALKS)
        hot = (48.7 <= t < 92) or (99.7 <= t < 137) or (166.5 <= t < 199.6)
        if t >= 236.0: kind = 'final'; ln = 2000
        elif in_walk: kind = kinds_walk[k % len(kinds_walk)]; ln = 12 if k % 2 == 0 else 8
        elif t < 21.3: kind = ['behind', 'side_dolly', 'front_mid'][k % 3] if t < 16 else 'front_mid'; ln = 8
        elif hot: kind = kinds_hot[k % len(kinds_hot)]; ln = [4, 4, 8, 4, 6, 8][k % 6]
        else: kind = kinds_calm[k % len(kinds_calm)]; ln = [8, 8, 12][k % 3]
        t2 = min(nb(t, ln) if ln < 1000 else DUR, DUR)
        if t2 - t < 1.0: t2 = min(t + 1.0, DUR)
        sh.append((t, t2, kind)); t = t2; k += 1
    return sh
INFO = pickle.load(open('/tmp/work/out/info.pkl', 'rb'))['info']

# ---------------------------------------------------------------- pose solver
def solve(i, ctrl, dyn, cam):
    c = ctrl; t = tt[i]; yaw = YAW[i] + c['yaw_add']; root = np.array([c['rdx'], 0, ZPOS[i] + c['rdz']]); R0 = rot_y(yaw)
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
        T = P4 + chest @ np.array([sg * c['hx' + s], c['hy' + s], c['hz' + s]]); Ru, Rlw = two_bone(A, T, a['l1'], a['l2'], chest @ pole_l, a['d10'], a['d20'], np.array([0, 0, -1.0]))
        Rl[a['sh2']] = Rw[a['sh1']].T @ Ru; Rl[a['el']] = Ru.T @ Rlw
        Rl[a['wr']] = rot_x(c['ht' + s]) @ rot_z(sg * -c['hf' + s] * 0.8) @ rot_y(0.0)
        lg = LEG[s]; H = Pw[lg['th']]; fy = sg * (0.14 + c['fy' + s]); lat = sg * (abs(ANK_X) + c['fx' + s])
        tgt = root + R0 @ np.array([lat, ANK_Y + c['fl' + s], ANK_Z + c['fz' + s]]); pole_w = R0 @ unit(np.array([sg * 0.18, 0, 1.0]))
        Ru, Rlw = two_bone(H, tgt, lg['l1'], lg['l2'], pole_w, lg['d10'], lg['d20'], np.array([0, 0, 1.0]))
        Rl[lg['th']] = Rw[par[lg['th']]].T @ Ru; Rl[lg['kn']] = Ru.T @ Rlw
        Rfoot = rot_y(yaw + fy) @ rot_x(-0.25 * clip(c['fl' + s] / 0.1, 0, 1.6)); Rl[lg['an']] = Rlw.T @ Rfoot; Rl[lg['to']] = rot_x(0.35 * clip(c['fl' + s] / 0.1, 0, 1.5))
    Rw, Pw = fk2(Rl, Tl, root)
    return sk.skin(Rw, Pw), Rw, Pw, root

# ---------------------------------------------------------------- sprites + grade
prng = np.random.default_rng(99)
PET = dict(x=prng.uniform(-28, 28, 190), y=prng.uniform(0, 15, 190), z=prng.uniform(-28, 28, 190), v=prng.uniform(0.35, 0.8, 190), ph=prng.uniform(0, 6.28, 190), sz=prng.uniform(0.05, 0.085, 190), w=prng.uniform(0.3, 1.0, 190))
MOTE = dict(x=prng.uniform(-18, 18, 60), y=prng.uniform(0.3, 9, 60), z=prng.uniform(-18, 18, 60), ph=prng.uniform(0, 6.28, 60), sz=prng.uniform(0.12, 0.45, 60), cyan=prng.random(60) < 0.45)
SPK = dict(r=prng.uniform(0.35, 1.3, 16), h=prng.uniform(0.25, 2.0, 16), ph=prng.uniform(0, 6.28, 16), f=prng.uniform(0.35, 0.9, 16), sz=prng.uniform(0.09, 0.2, 16))
def sprites(i, c, hot):
    t = tt[i]; cx, cz = c[0], c[2]; out = []
    for k in range(len(PET['x'])):
        x = (PET['x'][k] + 0.8 * t + 0.7 * np.sin(0.8 * t + PET['ph'][k]) + 28) % 56 - 28; z = (PET['z'][k] + 0.2 * t + 0.7 * np.cos(0.6 * t + PET['ph'][k]) + 28) % 56 - 28
        y = (PET['y'][k] - PET['v'][k] * t) % 15.0; out.append([cx + x, y, cz + z, PET['sz'][k], 1.0, 0.72, 0.84, 0.95, 2, PET['ph'][k] + t * (0.8 + PET['w'][k]), PET['w'][k], 1.0])
    for k in range(len(MOTE['x'])):
        a = MOTE['ph'][k]; out.append([cx + MOTE['x'][k] + 1.5 * np.sin(0.3 * t + a), MOTE['y'][k] + 0.6 * np.sin(0.4 * t + a * 2), cz + MOTE['z'][k] + 1.5 * np.cos(0.25 * t + a), MOTE['sz'][k], *((0.25, 0.8, 1.0) if MOTE['cyan'][k] else (1.0, 0.45, 0.8)), 0.10 + 0.05 * np.sin(t + a), 0, 0, 0, 0])
    pulse = (0.5 + 0.5 * np.cos(2 * np.pi * BP[i])) ** 3
    for k in range(len(SPK['r'])):
        a = SPK['ph'][k] + t * 0.4; tw = max(0.0, np.sin(2 * np.pi * (t * SPK['f'][k] + SPK['ph'][k]))) ** 6
        amp = tw * (0.6 + 0.9 * hot) + 0.25 * pulse * hot * (k % 3 == 0)
        out.append([cx + SPK['r'][k] * np.cos(a), SPK['h'][k], cz + SPK['r'][k] * np.sin(a), SPK['sz'][k] * (0.8 + 0.5 * amp), 1.0, 0.92 - 0.1 * (k % 2), 0.82, amp * 1.4, 1, 0.3 * k + t * 0.5, 0, 0])
    return np.array(out, np.float32)

def run(limit=None, only=None):
    t0 = time.time(); sh = plan_shots(); sh_json = []
    for n, (a, b, kind) in enumerate(sh):
        i0 = int(round(a * FPS)); i1 = min(NF, int(round(b * FPS))); ang = float(rng.choice([-1, 1]) * rng.uniform(0.15, 0.75)); sgn = float(rng.choice([-1, 1]))
        if i1 > i0: make_shot(i0, i1, kind, ang, sgn); SHOT[i0:i1] = n
        sh_json.append(dict(t0=a, t1=b, kind=kind))
    json.dump(sh_json, open('/tmp/work/out/shots.json', 'w'))
    dyn = Dyn(); dyn_frames = []
    def gen():
        prev_yaw = YAW[0]
        for i in range(NF if limit is None else limit):
            if only is not None and i not in only: pass
            ctrl = controls(i); yrate = ((((YAW[i] + ctrl['yaw_add'] - prev_yaw) + np.pi) % (2 * np.pi)) - np.pi) * FPS if i else 0.0
            if i: dyn.step(np.array([0, 0, ZPOS[i]]), (( (YAW[i] + ctrl['yaw_add']) - ((YAW[i - 1]) + 0.0)) * FPS) if False else yrate)
            prev_yaw = YAW[i] + ctrl['yaw_add']
            B, Rw, Pw, root = solve(i, ctrl, dyn, CAM[i]); dyn.push(Pw, Rw)
            t = tt[i]; hot = float(ss(t, 48.7, 49.5) * (1 - ss(t, 92, 93))) + float(ss(t, 99.7, 100.5) * (1 - ss(t, 137, 138))) + float(ss(t, 166.5, 167.5) * (1 - ss(t, 199.6, 200.6)))
            extra = scene.dyn_matrices(INFO, t, N)
            sun_k = 1.0 + 0.12 * ss(t, 150, 240); warm = ss(t, 120, 235)
            fade = float(ss(t, 0.0, 1.2) * (1 - ss(t, 238.0, 240.9)))
            focus = float(np.linalg.norm(CAM[i] - (root + np.array([0, 1.3, 0])))) if SHOT[i] > 3 else float(np.linalg.norm(CAM[i] - TGT[i]))
            if SHOT[i] <= 3: focus = 400.0 if DOFK[i] == 0 else float(np.linalg.norm(CAM[i] - TGT[i]))
            h = make_hdr(CAM[i], TGT[i], FOV[i], dof=DOFK[i], focus=focus, roll=ROLL[i], t=t, shc=(root[0], 1.0, root[2]), shr=22.0, fade=fade, bloom=0.30 + 0.14 * hot,
                         sun_col=np.array([1.5, 1.34, 1.12]) * sun_k * (1 + 0.05 * hot) * np.array([1 + 0.10 * warm, 1.0, 1 - 0.12 * warm]), amb=np.array([0.30, 0.42, 0.68]) * np.array([1 + 0.06 * warm, 1.0, 1 - 0.05 * warm]), tint=(1.0 + 0.03 * warm, 1.0, 1.0 - 0.04 * warm))
            yield h, np.concatenate([B, extra], 0), sprites(i, root, hot)
    write_frames('/tmp/work/out/frames.bin', '/tmp/work/out/idx.bin', gen())
    print('frames written', time.time() - t0, 's')

if __name__ == '__main__':
    lim = int(sys.argv[1]) if len(sys.argv) > 1 else None
    run(lim)
