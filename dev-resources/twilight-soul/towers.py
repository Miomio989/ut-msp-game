"""Twilight Soul - architecture v2: varied gothic towers (flared plinths, corbelled galleries, stepped keeps, pinnacle turrets,
ribbed spires, dormers) and far-off cathedral halls.  Replaces the single cylinder+cone 'pencil' of earlier sessions."""
import numpy as np
from worldlib import *
from geo import *
V3 = lambda m: (m[0], m[1], m[2], m[3], np.ones((len(m[0]), 4)))
PROFS = [
    [(1.35, 0), (1.2, 0.03), (1.04, 0.07), (1.0, 0.12), (0.97, 0.55), (0.95, 0.80), (1.12, 0.815), (1.20, 0.84), (1.20, 0.88), (1.0, 0.895), (0.97, 1.0)],
    [(1.45, 0), (1.0, 0.05), (1.0, 0.40), (1.12, 0.41), (0.82, 0.43), (0.82, 0.70), (0.93, 0.71), (0.62, 0.73), (0.62, 1.0)],
    [(1.30, 0), (1.1, 0.04), (0.95, 0.10), (0.82, 0.50), (0.70, 0.85), (0.84, 0.87), (0.84, 0.92), (0.68, 0.93), (0.68, 1.0)],
]
def _R(a): c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

def dormer(W, S, cx, cy, cz, yaw, w=1.5, h=2.3, d=1.5, name='dormer'):
    R = _R(yaw); sm = MB(1.5); gm = MB(1.0); rm = MB(2.0)
    P = lambda x, y, z: R @ np.array([x, y, z]) + np.array([cx, cy, cz])
    hw = w / 2
    sm.quad(P(-hw, 0, d), P(-hw, 0, 0), P(-hw, h, 0), P(-hw, h, d)); sm.quad(P(hw, 0, 0), P(hw, 0, d), P(hw, h, d), P(hw, h, 0))
    sm.quad(P(-hw, 0, d), P(hw, 0, d), P(hw, h, d), P(-hw, h, d))
    gm.quad(P(-hw * 0.7, 0.15, d + 0.02), P(hw * 0.7, 0.15, d + 0.02), P(hw * 0.7, h * 0.95, d + 0.02), P(-hw * 0.7, h * 0.95, d + 0.02), uv=np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float), n=R @ np.array([0, 0, 1.0]))
    hr = w * 0.9; ap = P(0, h + hr, d * 0.5)
    rm.quad(P(-hw - 0.15, h, d + 0.25), P(hw + 0.15, h, d + 0.25), ap + R @ np.array([0, 0, 0.5]), ap + R @ np.array([0, 0, 0.5]))
    rm.quad(P(-hw - 0.15, h, d + 0.25), ap + R @ np.array([0, 0, 0.5]), P(0, h + hr, -0.5), P(-hw - 0.15, h, -0.2)); rm.quad(P(hw + 0.15, h, -0.2), P(0, h + hr, -0.5), ap + R @ np.array([0, 0, 0.5]), P(hw + 0.15, h, d + 0.25))
    emit(W, sm, S['stone2'], name); emit(W, gm, S['glass_win'], name + '_glass'); emit(W, rm, S['slate'], name + '_roof')

def tower(W, S, x, z, y0, r, h, roof_h, segs=18, name='tower'):
    rr = np.random.default_rng(int(abs(x * 13 + z * 7 + r * 3)) % 100003); far = name in ('far_tower', 'citadel')
    kind = int(rr.integers(0, 3)) if (far or name == 'tower') else 0
    pf = PROFS[kind]; top = pf[-1][0]
    emit(W, V3(lathe([(r * a, y0 + h * b) for a, b in pf], segs, c=(x, 0, z), uvs=14.0)), S['facade_g'], name)
    rp = [(1.14, 0), (1.04, 0.04), (0.80, 0.22), (0.55, 0.45), (0.33, 0.68), (0.14, 0.86), (0.05, 0.96), (0.0, 1.0)]
    emit(W, V3(lathe([(r * top * a, y0 + h + roof_h * b) for a, b in rp], segs, c=(x, 0, z), uvs=6.0)), S['slate'], name + '_roof')
    emit(W, V3(lathe([(0.0, y0 + h + roof_h * 0.98), (r * 0.05, y0 + h + roof_h * 0.99), (r * 0.03, y0 + h + roof_h + r * 0.35), (0, y0 + h + roof_h + r * 0.55)], 6, c=(x, 0, z), uvs=1.0)), S['gold'], name + '_fin')
    nrib = 8 if not far else 6; rb = MB(1.0); rt = r * top
    for k in range(nrib):    # gilded spire ribs with crockets
        a = k * 2 * np.pi / nrib; d = np.array([np.cos(a), 0, np.sin(a)]); fr = np.linspace(0, 0.97, 9); rad = np.array([rt * q for q in np.interp(fr, [b for _, b in rp][::1], [a_ for a_, _ in rp])]) * 1.0
        path = np.array([[x, 0, z]]) + np.stack([d[0] * rad * 1.0, y0 + h + roof_h * fr, d[2] * rad], 1) * 1.0
        path = np.stack([x + d[0] * rad * 1.03, y0 + h + roof_h * fr + 0.0, z + d[2] * rad * 1.03], 1)
        rb.mesh(*tube(path, np.linspace(0.05 * r, 0.02 * r, 9) + 0.04, 5, 2.0))
    emit(W, rb, S['gold_flat'], name + '_ribs')
    if not far and r >= 5.0:
        sm = MB(2.0); cm = MB(3.0); nt = 6 if r > 8 else 4
        for k in range(nt):    # pinnacled turrets hugging the shaft
            a = (k + 0.5) * 2 * np.pi / nt; tx, tz = x + np.cos(a) * r * 1.02, z + np.sin(a) * r * 1.02; hh = h * rr.uniform(0.45, 0.7); tr = r * 0.13
            sm.mesh(*lathe([(tr * 1.5, y0), (tr * 1.2, y0 + 0.6), (tr, y0 + 1.5), (tr, y0 + hh), (tr * 1.3, y0 + hh + 0.3), (tr * 1.0, y0 + hh + 0.6)], 10, c=(tx, 0, tz), uvs=3.0))
            cm.mesh(*lathe([(tr * 1.15, y0 + hh + 0.6), (tr * 0.8, y0 + hh + tr * 2.2), (tr * 0.3, y0 + hh + tr * 5.0), (0.0, y0 + hh + tr * 7.0)], 10, c=(tx, 0, tz), uvs=2.0))
        emit(W, sm, S['stone2'], name + '_turrets'); emit(W, cm, S['slate'], name + '_turret_caps')
        for k in range(4 if r > 8 else 2):    # dormers on the spire
            a = k * 2 * np.pi / (4 if r > 8 else 2) + 0.4; f = 0.28; rad = rt * (1.04 * (1 - f / 0.22) + 0.8 * (f / 0.22)) if f < 0.22 else rt * np.interp(f, [0.22, 0.45], [0.80, 0.55]) * 1.0
            hy = y0 + h + roof_h * f; dormer(W, S, x + np.cos(a) * rad * 0.82, hy - 0.5, z + np.sin(a) * rad * 0.82, -(a) + np.pi / 2, w=r * 0.22, h=r * 0.34, d=r * 0.3, name=name + '_dormer')

def hall(W, S, x, z, y0, L, w, hw_, yaw, name='far_hall'):
    """distant cathedral hall: buttressed nave, steep ridge roof, west towers"""
    R = _R(yaw); P = lambda a, b, c: R @ np.array([a, b, c]) + np.array([x, y0, z]); mb = MB(14.0); rm = MB(10.0); hr = w * 0.62
    mb.quad(P(-w / 2, 0, -L / 2), P(-w / 2, 0, L / 2), P(-w / 2, hw_, L / 2), P(-w / 2, hw_, -L / 2)); mb.quad(P(w / 2, 0, L / 2), P(w / 2, 0, -L / 2), P(w / 2, hw_, -L / 2), P(w / 2, hw_, L / 2))
    mb.quad(P(-w / 2, 0, L / 2), P(w / 2, 0, L / 2), P(w / 2, hw_, L / 2), P(-w / 2, hw_, L / 2)); mb.quad(P(w / 2, 0, -L / 2), P(-w / 2, 0, -L / 2), P(-w / 2, hw_, -L / 2), P(w / 2, hw_, -L / 2))
    mb.quad(P(-w / 2, hw_, L / 2), P(w / 2, hw_, L / 2), P(0, hw_ + hr, L / 2), P(0, hw_ + hr, L / 2)); mb.quad(P(w / 2, hw_, -L / 2), P(-w / 2, hw_, -L / 2), P(0, hw_ + hr, -L / 2), P(0, hw_ + hr, -L / 2))
    rm.quad(P(-w / 2 - 1, hw_ - 1, -L / 2 - 1), P(-w / 2 - 1, hw_ - 1, L / 2 + 1), P(0, hw_ + hr + 1, L / 2 + 1), P(0, hw_ + hr + 1, -L / 2 - 1)); rm.quad(P(w / 2 + 1, hw_ - 1, L / 2 + 1), P(w / 2 + 1, hw_ - 1, -L / 2 - 1), P(0, hw_ + hr + 1, -L / 2 - 1), P(0, hw_ + hr + 1, L / 2 + 1))
    emit(W, V3(mb.get()), S['facade_g'], name); emit(W, rm, S['slate'], name + '_roof')
    sp = MB(3.0)
    for k, zz in enumerate(np.linspace(-L / 2 + 6, L / 2 - 6, int(L // 22) + 2)):
        for sg in (-1, 1):
            c = P(sg * (w / 2 + 3.5), 0, zz); sp.mesh(*lathe([(2.4, 0), (1.6, hw_ * 0.45), (1.9, hw_ * 0.5), (1.2, hw_ * 0.95), (0.9, hw_ * 1.0), (0.0, hw_ * 1.0 + 9.0)], 6, c=(c[0], 0, c[2]), uvs=6.0))
    emit(W, sp, S['stone2'], name + '_buttress_spires')
    for sg in (-1, 1):
        c = P(sg * w * 0.32, 0, -L / 2 - 4); tower(W, S, c[0], c[2], y0, w * 0.13, hw_ * 1.5, hw_ * 0.9, 10, 'far_tower')
