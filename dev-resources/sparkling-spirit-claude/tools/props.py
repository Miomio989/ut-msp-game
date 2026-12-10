"""Interactive props as skinned dynamic objects (one or more bones each)."""
import numpy as np
from core import *
from world import arch_y, Y1

def _skin(me, ranges):
    n = me.nv; BI = np.zeros((n, 4), np.uint16); BW = np.zeros((n, 4), np.float32); BW[:, 0] = 1
    for a, b, bone in ranges: BI[a:b, 0] = bone
    me.BI = [BI]; me.BW = [BW]; me.skinned = True

def _rigid(sc, name, me, bone): _skin(me, [(0, me.nv, bone)]); return sc.add_dynamic(name, me)

def door_leaf(sc, M, name, w, h, thick=0.45):
    me = Mesh(); b = sc.alloc_bones(1); xs = np.linspace(0, -w, 12); ys = arch_y(xs, 2 * w, h)
    poly = np.array([(0, 0), (w, 0)] + [(w, ys[-1])] if False else [(0.0, 0.0), (w, 0.0), (w, float(ys[-1]))] + [(w + x, float(y)) for x, y in zip(xs[::-1][1:], ys[::-1][1:])])
    poly = np.array([(0.0, 0.0), (w, 0.0), (w, float(arch_y(-w, 2 * w, h)))] + [(w + x, float(arch_y(x, 2 * w, h))) for x in np.linspace(-w, 0, 12)[1:]])
    poly = poly[::1]
    extrude_convex(me, poly, -thick / 2, thick / 2, M['wood'], 2.0, caps=True)
    for yy in np.linspace(1.2, h * 0.7, 5): box(me, (w / 2, yy, thick / 2 + 0.02), (w * 0.95, 0.16, 0.05), M['gold'], 1.0)
    for xx in np.linspace(0.3, w - 0.3, max(int(w), 3)):
        for yy in np.linspace(1.0, h * 0.75, int(h / 1.2)): lathe(me, [(0.0, 0), (0.07, 0.0), (0.05, 0.05), (0.0, 0.06)], M['gold'], (xx, yy, thick / 2 + 0.03), 6, 1.0) if False else box(me, (xx, yy, thick / 2 + 0.04), (0.1, 0.1, 0.06), M['gold'], 1.0)
    box(me, (w * 0.12, h * 0.38, thick / 2 + 0.05), (0.16, 0.5, 0.08), M['gold'], 1.0)
    return dict(obj=_rigid(sc, name, me, b), bone=b)

def curtain(sc, M, name, width=2.4, height=9.2):
    me = Mesh(); b = sc.alloc_bones(1); u = np.linspace(0, width, 41); v = np.linspace(0, height, 9)
    G = np.zeros((len(u), len(v), 3)); G[..., 0] = u[:, None]; G[..., 1] = -v[None, :]; G[..., 2] = 0.13 * np.sin(u[:, None] / width * np.pi * 2 * 5) * (1 - 0.25 * v[None, :] / height)
    grid(me, G, M['velvet'], 1.6, ao=0.55); box(me, (width / 2, 0.15, 0.0), (width + 0.2, 0.08, 0.08), M['gold'], 1.0)
    return dict(obj=_rigid(sc, name, me, b), bone=b)

def build_props(sc, M):
    P = {}
    me = Mesh(); b = sc.alloc_bones(1)
    lathe(me, [(0.0, 0.0), (0.042, 0.0), (0.047, 0.02), (0.047, 0.17), (0.04, 0.21), (0.02, 0.25), (0.016, 0.31), (0.02, 0.315), (0.0, 0.315)], M['wine'], (0, 0, 0), 14, 1.0)
    lathe(me, [(0.0486, 0.05), (0.0486, 0.14)], M['cloth'], (0, 0, 0), 14, 0.3); P['bottle'] = dict(obj=_rigid(sc, 'bottle', me, b), bone=b)
    me = Mesh(); b = sc.alloc_bones(1)
    lathe(me, [(0.0, 0.0), (0.035, 0.0), (0.03, 0.006), (0.006, 0.012), (0.005, 0.08), (0.03, 0.095), (0.042, 0.125), (0.04, 0.16), (0.033, 0.168)], M['glasscl'], (0, 0, 0), 14, 1.0)
    lathe(me, [(0.0, 0.098), (0.039, 0.125), (0.0375, 0.15), (0.0, 0.15)], M['wine'], (0, 0, 0), 14, 1.0); P['glass'] = dict(obj=_rigid(sc, 'glass', me, b), bone=b)
    me = Mesh(); b = sc.alloc_bones(1)
    tube(me, np.array([[0, 0, 0], [0.004, 0.15, 0.0], [0, 0.32, 0.0]]), 0.006, M['stem'], 6, 1.0)
    for yy, a in ((0.1, 0.0), (0.18, 2.5)): quad(me, (0, yy, 0), (0.05 * np.cos(a), yy + 0.03, 0.05 * np.sin(a)), (0.09 * np.cos(a), yy + 0.0, 0.09 * np.sin(a)), (0.05 * np.cos(a), yy - 0.02, 0.05 * np.sin(a)), M['stem'], 0.2)
    for rr, yy, hh in ((0.012, 0.31, 0.03), (0.028, 0.325, 0.034), (0.036, 0.335, 0.03), (0.03, 0.34, 0.02)): lathe(me, [(0.004, yy - 0.02), (rr, yy), (rr * 1.15, yy + hh * 0.6), (rr * 0.8, yy + hh)], M['petal'], (0, 0, 0), 9, 0.2)
    P['rose'] = dict(obj=_rigid(sc, 'rose', me, b), bone=b)
    me = Mesh(); b = sc.alloc_bones(1)
    tube(me, np.array([[0, -0.02, 0], [0, 0.18, 0], [0, 0.34, 0]]), np.array([0.011, 0.009, 0.0045]), M['wand'], 7, 1.0)
    for yy in (0.06, 0.3): lathe(me, [(0.014, yy), (0.014, yy + 0.01)], M['gold'], (0, 0, 0), 8, 1.0)
    lathe(me, [(0.0, 0.335), (0.014, 0.35), (0.012, 0.38), (0.0, 0.405)], M['crystal'], (0, 0, 0), 8, 1.0); P['wand'] = dict(obj=_rigid(sc, 'wand', me, b), bone=b)
    me = Mesh(); b = sc.alloc_bones(1)
    lathe(me, [(0.0, 0.0), (0.07, 0.0), (0.06, 0.015), (0.02, 0.04), (0.018, 0.1), (0.04, 0.12), (0.035, 0.14), (0.0, 0.14)], M['gold'], (0, 0, 0), 12, 1.0)
    lathe(me, [(0.0, 0.14), (0.019, 0.14), (0.019, 0.27), (0.0, 0.27)], M['candle'], (0, 0, 0), 8, 1.0); P['candle'] = dict(obj=_rigid(sc, 'candle', me, b), bone=b)
    # fan: handle + 9 blades
    me = Mesh(); bh = sc.alloc_bones(1); bl = sc.alloc_bones(9); ranges = []
    n0 = me.nv; lathe(me, [(0.0, -0.1), (0.012, -0.1), (0.01, 0.0), (0.012, 0.03), (0.0, 0.03)], M['gold'], (0, 0, 0), 8, 1.0); ranges.append((n0, me.nv, bh))
    for i in range(9):
        n0 = me.nv; z = (i - 4) * 0.0012
        quad(me, (-0.006, 0.02, z), (0.006, 0.02, z), (0.026, 0.27, z), (-0.026, 0.27, z), M['fan'], 0.3, ao=1.0); quad(me, (-0.026, 0.27, z), (0.026, 0.27, z), (0.006, 0.02, z), (-0.006, 0.02, z), M['fan'], 0.3, ao=1.0)
        box(me, (0.0, 0.27, z), (0.054, 0.01, 0.003), M['gold'], 1.0); ranges.append((n0, me.nv, bl + i))
    _skin(me, ranges); P['fan'] = dict(obj=sc.add_dynamic('fan', me), bone=bh, blades=bl)
    # doors
    for nm, w, h in (('portalL', 5.0, 16.0), ('portalR', 5.0, 16.0), ('balconyS', 2.2, 10.5), ('balconyN', 2.2, 10.5)): P[nm] = door_leaf(sc, M, nm, w, h)
    P['curtainN'] = curtain(sc, M, 'curtainN'); P['curtainS'] = curtain(sc, M, 'curtainS')
    return P
