"""Vibrant Mood - rig / animation core: FK, 2-bone IK, footstep planner, face (lip-sync), spring-damped hair & skirt."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot

def RX(a): c, s = np.cos(a), np.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
def RY(a): c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
def RZ(a): c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
def n3(v): v = np.asarray(v, float); return v / max(np.linalg.norm(v), 1e-9)
def sm(x): x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)
def frame(f, u):
    f = n3(f); s = np.cross(f, u)
    if np.linalg.norm(s) < 1e-6: s = np.cross(f, [0.0, 0, 1])
    s = n3(s); return np.stack([s, f, np.cross(s, f)], 1)
def aim(f0, u0, f1, u1): return frame(f1, u1) @ frame(f0, u0).T
def angdiff(a, b): return (a - b + np.pi) % (2 * np.pi) - np.pi
def rvec(R): return Rot.from_matrix(R).as_rotvec()
def rmat(v): return Rot.from_rotvec(v).as_matrix()

class Rig:
    def __init__(s, ch):
        s.n = ch['nb']; s.par = ch['parent']; s.rest = ch['rest']; s.idx = ch['idx']; s.names = ch['names']
        assert all(s.par[i] < i for i in range(s.n))
        s.off = np.array([s.rest[i] - (s.rest[s.par[i]] if s.par[i] >= 0 else 0) for i in range(s.n)])
        s.rl = np.tile(np.eye(3), (s.n, 1, 1)); s.tl = np.zeros((s.n, 3))
    def reset(s): s.rl[:] = np.eye(3); s.tl[:] = 0
    def fk(s, R0, p0):
        n = s.n; Rw = np.empty((n, 3, 3)); Pw = np.empty((n, 3)); par = s.par; rl = s.rl; tl = s.tl; off = s.off
        for i in range(n):
            p = par[i]
            if p < 0: Rw[i] = R0 @ rl[i]; Pw[i] = p0 + R0 @ tl[i]
            else: Rw[i] = Rw[p] @ rl[i]; Pw[i] = Pw[p] + Rw[p] @ (off[i] + tl[i])
        return Rw, Pw
    def palette(s, Rw, Pw):
        pal = np.zeros((s.n, 3, 4)); pal[:, :, :3] = Rw; pal[:, :, 3] = Pw - np.einsum('nij,nj->ni', Rw, s.rest); return pal

def two_bone(H, A, l1, l2, pole):
    """returns knee/elbow position for a 2-bone chain from H to A (clamped to reach)."""
    v = A - H; d = np.linalg.norm(v); d = np.clip(d, abs(l1 - l2) + 1e-3, (l1 + l2) * 0.998); dirv = n3(v); A2 = H + dirv * d
    a = (l1 * l1 - l2 * l2 + d * d) / (2 * d); h = np.sqrt(max(l1 * l1 - a * a, 0)); pp = pole - dirv * np.dot(pole, dirv)
    if np.linalg.norm(pp) < 1e-6: pp = np.cross(dirv, [1.0, 0, 0])
    return H + dirv * a + n3(pp) * h, A2, n3(pp)

class Feet:
    """footstep planner: plants feet, steps when the body leaves them behind. positions xz; y from ground function."""
    def __init__(s): s.f = None
    def reset(s, p, yaw):
        c, sn = np.cos(yaw), np.sin(yaw); right = np.array([c, -sn]); s.f = [dict(pos=np.array(p) + right * sd * 0.11, yaw=yaw, sw=None) for sd in (-1, 1)]
    def update(s, p, yaw, vel, gy, dt=1 / 24.0):
        p = np.asarray(p, float); vel = np.asarray(vel, float)
        if s.f is None: s.reset(p, yaw)
        c, sn = np.cos(yaw), np.sin(yaw); right = np.array([c, -sn]); fwd = np.array([-sn, -c]); sp = np.linalg.norm(vel)
        for k, sd in enumerate((-1, 1)):
            f = s.f[k]; o = s.f[1 - k]; ideal = p + right * sd * 0.115
            if f['sw'] is not None:
                w = f['sw']; w['t'] += dt / w['dur']
                if w['t'] >= 1: f['pos'] = w['to'].copy(); f['yaw'] = w['yaw1']; f['sw'] = None
                continue
            err = np.linalg.norm(ideal + vel * 0.16 - f['pos']); yerr = abs(angdiff(yaw, f['yaw']))
            thr = 0.19 if sp < 0.3 else 0.17
            if (err > thr or yerr > 0.9) and (o['sw'] is None or o['sw']['t'] > 0.55):
                dur = float(np.clip(0.44 - 0.07 * sp, 0.26, 0.46)); to = ideal + vel * dur * 0.62
                f['sw'] = dict(t=0.0, dur=dur, frm=f['pos'].copy(), to=to, yaw0=f['yaw'], yaw1=yaw, lift=0.055 + 0.03 * min(sp, 2.0))
        out = []
        for k, sd in enumerate((-1, 1)):
            f = s.f[k]; w = f['sw']
            if w is None: pos = f['pos']; y = gy(pos[0], pos[1]); yw = f['yaw']; u = 0.0; lift = 0.0; pitch = 0.0
            else:
                u = float(np.clip(w['t'], 0, 1)); e = sm(u); pos = w['frm'] + (w['to'] - w['frm']) * e; yw = w['yaw0'] + angdiff(w['yaw1'], w['yaw0']) * e
                y0 = gy(*w['frm']); y1 = gy(*w['to']); y = y0 + (y1 - y0) * sm(u * 1.25) + w['lift'] * np.sin(np.pi * u) + max(0, y1 - y0) * 0.6 * np.sin(np.pi * min(1, u * 1.4)); pitch = 0.5 * np.sin(np.pi * u) * (1 if u < 0.5 else -0.6) * min(1, sp + 0.3)
            out.append(dict(x=pos[0], y=y, z=pos[1], yaw=yw, pitch=pitch, u=u, sw=w is not None))
        return out

class Performer:
    def __init__(s, ch):
        s.ch = ch; s.rig = Rig(ch); s.feet = Feet(); I = ch['idx']; s.I = I; r = s.rig.rest
        s.L = dict(hip=I['leg left thigh'], knee=I['leg left knee'], ank=I['leg left ankle'], toe=I['leg left toes'], sh=I['arm left shoulder 2'], el=I['arm left elbow'], wr=I['arm left wrist'], col=I['collar left'])
        s.R = dict(hip=I['leg right thigh'], knee=I['leg right knee'], ank=I['leg right ankle'], toe=I['leg right toes'], sh=I['arm right shoulder 2'], el=I['arm right elbow'], wr=I['arm right wrist'], col=I['collar right'])
        for S_ in (s.L, s.R):
            S_['l1'] = np.linalg.norm(r[S_['knee']] - r[S_['hip']]); S_['l2'] = np.linalg.norm(r[S_['ank']] - r[S_['knee']])
            S_['a1'] = np.linalg.norm(r[S_['el']] - r[S_['sh']]); S_['a2'] = np.linalg.norm(r[S_['wr']] - r[S_['el']]); S_['ank_h'] = r[S_['ank']][1]
        s.hips_y = r[I['root hips']][1]
        pre = lambda side: [I[f'arm {side} finger {f}{l}'] for f in (2, 3, 4, 5, 1) for l in 'abc']
        s.fingers = dict(left=pre('left'), right=pre('right'))
        s.fdir0 = dict(left=n3(r[I['arm left finger 3a']] - r[I['arm left wrist']]), right=n3(r[I['arm right finger 3a']] - r[I['arm right wrist']]))
        s.skirt = [i for i, n in enumerate(ch['names']) if n.startswith('skirt')]; s.hair = [i for i, n in enumerate(ch['names']) if n.startswith('hair') and 'unused' not in n]
        s.state = {i: [np.zeros(3), np.zeros(3)] for i in s.skirt + s.hair}; s.prev = None; s.prev2 = None; s.hpv = None
    def warm(s): s.feet.f = None; s.prev = None; s.prev2 = None
    def frame(s, c, dt=1 / 24.0):
        rg = s.rig; rg.reset(); I = s.I; rl = rg.rl; tl = rg.tl
        p = np.asarray(c['p'], float); yaw = c['yaw']; R0 = RY(yaw); gy = c['gy']; vel = np.asarray(c.get('vel', (0, 0)), float)
        sit = c.get('sit')
        if sit is None: fts = s.feet.update(p, yaw, vel, gy, dt)
        else:
            s.feet.f = None; fts = []
            for k, sd in enumerate((-1, 1)):
                fx, fz, fy_, fyaw = sit['feet'][k]; fts.append(dict(x=fx, y=fy_, z=fz, yaw=fyaw, pitch=0.0, u=0, sw=False))
        sway, bob = c.get('sway', 0.0), c.get('bob', 0.0)
        # swing-phase weight shift & dip
        wL = fts[0]['sw']; wR = fts[1]['sw']; shift = (0.5 if wL else 0.0) * 0.03 + (-0.5 if wR else 0.0) * 0.03
        dip = -0.012 * sum(np.sin(np.pi * f['u']) for f in fts if f['sw'])
        gyp = np.mean([f['y'] for f in fts if not f['sw']] or [f['y'] for f in fts])
        s.sm_y = gyp if getattr(s, 'sm_y', None) is None or sit is not None or abs(gyp - s.sm_y) > 0.6 else s.sm_y + (gyp - s.sm_y) * 0.35
        dy = (s.sm_y if sit is None else sit['hips'][1] - s.hips_y) + bob + dip - 0.012
        # torso / head
        ls, sd_, tw = [np.radians(x) for x in c.get('torso', (0, 0, 0))]
        for b, w in (('spine lower', 0.3), ('spine middle', 0.35), ('spine upper', 0.35)): rl[I[b]] = RX(-ls * w) @ RZ(sd_ * w) @ RY(tw * w)
        hp, hy, hr = [np.radians(x) for x in c.get('head', (0, 0, 0))]
        rl[I['head neck lower']] = RX(hp * 0.4) @ RY(hy * 0.4) @ RZ(hr * 0.4); rl[I['head neck upper']] = RX(hp * 0.6) @ RY(hy * 0.6) @ RZ(hr * 0.6)
        ht, hrl = [np.radians(x) for x in c.get('hips', (0, 0))]
        rl[I['root hips']] = RY(ht) @ RZ(hrl)
        rl[I['pelvis']] = RY(-ht * 0.5)
        ch_ = (c.get('carry') or {})
        for side, S_ in (('left', s.L), ('right', s.R)):
            lift = np.radians(c.get('shoulder_lift', {}).get(side, 0.0)); rl[S_['col']] = RZ((lift if side == 'left' else -lift))
        ok = False
        for it in range(3):
            tl[I['root hips']] = (sway + shift, dy, 0.0) if sit is None else (sit['hips'][0] * 0 + sway, dy, 0.0)
            if sit is not None: tl[I['root hips']] = R0.T @ (np.array([sit['hips'][0], 0, sit['hips'][2]]) - np.array([p[0], 0, p[1]])) + np.array([0, dy, 0])
            Rw, Pw = rg.fk(R0, np.array([p[0], 0.0, p[1]]))
            need = 0.0
            for S_, f in zip((s.L, s.R), fts):
                A = np.array([f['x'], f['y'] + S_['ank_h'], f['z']]); H = Pw[S_['hip']]; d = np.linalg.norm(A - H); reach = (S_['l1'] + S_['l2']) * 0.985
                if d > reach: need = max(need, (d - reach) / max((H[1] - A[1]) / d, 0.35))
            if need < 1e-4: break
            dy -= need
        # legs
        pel = I['pelvis']
        for S_, f, sd in zip((s.L, s.R), fts, (-1, 1)):
            A = np.array([f['x'], f['y'] + S_['ank_h'], f['z']]); H = Pw[S_['hip']]; fwd = R0 @ np.array([0, 0, -1.0]); pole = n3(fwd + R0 @ np.array([sd * 0.22, 0, 0]))
            K, A2, pp = two_bone(H, A, S_['l1'], S_['l2'], pole); r = rg.rest
            f0 = r[S_['knee']] - r[S_['hip']]; Rth = aim(f0, [0, 0, -1.0], K - H, pp); f0b = r[S_['ank']] - r[S_['knee']]; Rsh = aim(f0b, [0, 0, -1.0], A2 - K, pp)
            Rft = RY(f['yaw']) @ RX(-f['pitch'] * 0.6)
            rl[S_['hip']] = Rw[pel].T @ Rth; rl[S_['knee']] = Rth.T @ Rsh; rl[S_['ank']] = Rsh.T @ Rft; rl[S_['toe']] = RX(0.35 * max(f['pitch'], 0) - 0.0)
        Rw, Pw = rg.fk(R0, np.array([p[0], 0.0, p[1]]))
        # arms
        probe = {}
        for side, S_ in (('left', s.L), ('right', s.R)):
            a = c['arm' + side[0].upper()]; sh = Pw[S_['sh']]
            if 'w' in a: T = np.asarray(a['w'], float)
            else:
                d_ = n3(np.array([a['d'][0], a['d'][1], -a['d'][2]])); T = sh + R0 @ d_ * (S_['a1'] + S_['a2']) * a.get('ext', 0.95)
            pol = a.get('pole', (-0.5 if side == 'left' else 0.5, -0.6, -0.5)); pole = R0 @ np.array([pol[0], pol[1], -pol[2]])
            E, T2, pp = two_bone(sh, T, S_['a1'], S_['a2'], pole); r = rg.rest
            sgn = -1.0 if side == 'left' else 1.0
            f0 = r[S_['el']] - r[S_['sh']]; Ru = aim(f0, [0, 0, 1.0], E - sh, pp); f0b = r[S_['wr']] - r[S_['el']]; Rf = aim(f0b, [0, 0, 1.0], T2 - E, pp)
            fd = np.array(a.get('fd', (sgn * 0.0, 0.0, 1.0)), float); pm = np.array(a.get('palm', (0.0, -1.0, 0.0)), float)
            Rh_w = frame(R0 @ np.array([fd[0], fd[1], -fd[2]]), R0 @ np.array([pm[0], pm[1], -pm[2]])) @ frame(s.fdir0[side], [0, -1.0, 0]).T
            Pr = Rw[rg.par[S_['sh']]]; rl[S_['sh']] = Pr.T @ Ru; rl[S_['el']] = Ru.T @ Rf; rl[S_['wr']] = Rf.T @ Rh_w
            curl = a.get('curl', 0.25); cv = np.broadcast_to(np.asarray(curl, float), (5,)) if np.ndim(curl) else np.array([curl * 0.7, curl, curl * 1.05, curl * 1.15, curl * 0.9])
            fg = s.fingers[side]; ang = (1 if side == 'left' else -1)
            for fi in range(5):
                for li, wgt in enumerate((0.85, 1.1, 0.8) if fi < 4 else (0.5, 0.7, 0.6)):
                    rl[fg[fi * 3 + li]] = RZ(ang * cv[fi] * wgt * 1.05) @ (RY(ang * 0.25 * cv[fi]) if (fi == 4 and li == 0) else np.eye(3))
            probe[side] = dict(wrist=T2, elbow=E, R=Rh_w, sh=sh)
        # face
        fc = c.get('face', {}); s._face(rl, tl, fc, I)
        Rw, Pw = rg.fk(R0, np.array([p[0], 0.0, p[1]]))
        hd = I['head neck upper']; Rh = Rw[hd]
        look = c.get('look')
        if look is not None:
            for nm in ('left', 'right'):
                ib = I['head eyeball ' + nm]; d = Rh.T @ (np.asarray(look) - Pw[ib]); d = n3(d); a_ = np.clip(np.arctan2(-d[0], -d[2]), -0.45, 0.45); b_ = np.clip(np.arcsin(np.clip(d[1], -1, 1)), -0.3, 0.3)
                rl[ib] = RY(a_ * c.get('look_w', 1.0)) @ RX(b_ * c.get('look_w', 1.0))
        s._secondary(rl, Rw, Pw, hp, hr, dt, c)
        Rw, Pw = rg.fk(R0, np.array([p[0], 0.0, p[1]]))
        probe.update(head=Pw[hd], Rhead=Rw[hd], eye=(Pw[I['head eyeball left']] + Pw[I['head eyeball right']]) / 2, chest=Pw[I['spine upper']], hips=Pw[I['root hips']], foot=[(f['x'], f['y'], f['z']) for f in fts],
                     lhand=Pw[s.L['wr']], rhand=Pw[s.R['wr']], Rw=Rw, Pw=Pw, mouth=Pw[I['head jaw']])
        return rg.palette(Rw, Pw), probe
    def _face(s, rl, tl, fc, I):
        jaw = fc.get('jaw', 0.0); wide = fc.get('wide', 0.0); rnd = fc.get('round', 0.0); smile = fc.get('smile', 0.25); blink = fc.get('blink', 0.0); brow = fc.get('brow', 0.0); sad = fc.get('inner', 0.0)
        rl[I['head jaw']] = RX(-np.radians(2.0 + 16.0 * jaw)); k = 0.0035
        for sd, nm in ((-1, 'left'), (1, 'right')):
            tl[I['head mouth corner ' + nm]] = (sd * k * (0.9 * smile + 0.8 * max(wide, 0) - 1.2 * rnd), k * (1.1 * smile - 0.2 * jaw), -k * 0.8 * rnd)
            tl[I['head eyelid upper ' + nm + ' 1']] = (0, -0.0065 * blink, 0); tl[I['head eyelid upper ' + nm + ' 2']] = (0, -0.0065 * blink, 0); tl[I['head eyelid upper ' + nm + ' 3']] = (0, -0.0065 * blink, 0)
            tl[I['head eyelid lower ' + nm + ' 2']] = (0, 0.0025 * blink + 0.0015 * smile, 0)
            for q in (1, 2, 3): tl[I[f'head eyebrow {nm} {q}']] = (sd * -0.001 * sad * (q == 1), 0.004 * brow + (0.003 * sad if q == 1 else 0), 0)
        tl[I['head lip upper middle']] = (0, 0.0015 * jaw, -0.002 * rnd); tl[I['head lip upper left']] = (0, 0.001 * jaw, 0); tl[I['head lip upper right']] = (0, 0.001 * jaw, 0)
        tl[I['head lip lower middle']] = (0, 0.0, -0.002 * rnd)
    def _secondary(s, rl, Rw, Pw, hp, hr, dt, c):
        I = s.I; pel = Pw[I['pelvis']]; head = Pw[I['head neck upper']]
        if s.prev is None: s.prev = (pel.copy(), head.copy()); s.prev2 = (pel.copy(), head.copy())
        ap = (pel - 2 * s.prev[0] + s.prev2[0]) / dt ** 2; ah = (head - 2 * s.prev[1] + s.prev2[1]) / dt ** 2; s.prev2 = s.prev; s.prev = (pel.copy(), head.copy())
        ap = np.clip(ap, -25, 25); ah = np.clip(ah, -25, 25); Rp = Rw[I['pelvis']]; Rh = Rw[I['head neck upper']]
        apl = Rp.T @ ap; ahl = Rh.T @ ah
        tl_ = rvec(rl[s.L['hip']]); tr_ = rvec(rl[s.R['hip']])
        for i in s.skirt:
            nm = s.ch['names'][i]; dep = nm[-1]; w = dict(a=0.62, b=0.26, c=0.18, d=0.12).get(dep, 0.2)
            side = tl_ if ' left ' in nm else tr_ if ' right ' in nm else (tl_ + tr_) * 0.5
            tgt = side * w + np.array([0.012 * apl[2], 0.0, -0.012 * apl[0]]) * (1 if dep == 'a' else 0.6) + np.array([0.0, 0, 0])
            s._spring(i, tgt, 210.0, 20.0, rl, dt)
        for i in s.hair:
            nm = s.ch['names'][i]; depth = 1.0 if nm[-1] in 'abcd' and nm[-1] != 'a' else 0.8
            tgt = np.array([0.045 * ahl[2], 0.0, -0.045 * ahl[0]]) * depth + np.array([-0.3 * hp, 0.0, -0.3 * hr]) * (0.5 if depth == 1.0 else 1.0)
            s._spring(i, tgt, 120.0, 9.0, rl, dt)
    def _spring(s, i, tgt, k, cdamp, rl, dt):
        x, v = s.state[i]; h = dt / 4
        for _ in range(4): a = k * (tgt - x) - cdamp * v; v = v + a * h; x = x + v * h
        s.state[i] = [x, v]; x = np.clip(x, -0.9, 0.9); rl[i] = rl[i] @ rmat(x)
