#!/usr/bin/env python3
"""Vibrant Mood director: timeline, choreography, lip-sync, props, camera, lights, VFX -> binary frame stream for render.c
usage: director.py stream F0 F1 > frames.bin   |   director.py sheet W H t1 t2 ... (writes /tmp/work/build/dir_sheet.jpg)"""
import numpy as np, json, os, sys, pickle, subprocess, time
from core import *
import look, anim
from anim import RX, RY, RZ, n3, sm, angdiff
from world import Y0, Y1, terrain_h, BENCH, ROSE_BUSH, DINE_STAND

FPS = 24; DUR = 241.0
META = pickle.load(open('/tmp/work/build/meta.pkl', 'rb')); CH = META['ch']; PR = META['props']; NB = META['nbones']; NOBJ = META['nobj']
LIGHTS = META['lights']; FLAMES = META['flames']; LAMPS = META['lamps']
VOC = json.load(open('/tmp/work/vocal.json')); VE = np.array(VOC['energy']); VF1 = np.array(VOC['f1'], float); VF2 = np.array(VOC['f2'], float)
BEAT = 60 / 140.0047; B0 = 0.2089795
bt = lambda t: (t - B0) / BEAT
D2R = np.pi / 180

# ---------------------------------------------------------------- path
S = lambda t0, t1, kind, pa, pb, yaw, style: dict(t0=t0, t1=t1, kind=kind, pa=np.array(pa, float), pb=None if pb is None else np.array(pb, float), yaw=yaw, style=style)
SEGS = [S(0, 8, 'hold', (0.6, -46.0), None, 180, 'idle'), S(8, 13, 'hold', (0.6, -46.0), None, 180, 'idle'), S(13, 20.8, 'walk', (0.6, -46.0), (0.2, -35.5), None, 'walk'), S(20.8, 34.5, 'walk', (0.2, -35.0), (0.0, -14.0), None, 'verse'),
        S(34.5, 39, 'walk', (0, 62), (0, 70), None, 'walk'), S(39, 48.2, 'dance', (0, 70.5), None, 0, 'chorus'), S(48.2, 58, 'walk', (-20, 98), (-39, 98), None, 'verse'), S(58, 66, 'walk', (-56, 98), (-71, 98), None, 'verse'),
        S(66, 74, 'walk', (-80, 99.5), (-87.35, 104.3), None, 'verse'), S(74, 81, 'hold', (-87.35, 104.3), None, 90, 'rose'), S(81, 88, 'walk', (-87.35, 104.3), (-97.6, 111.9), None, 'verse'), S(88, 92.8, 'sit', (-97.6, 111.9), (-99.1, 112.0), -90, 'sit'),
        S(92.8, 98, 'walk', (0, 127.5), (0, 137.5), None, 'walk'), S(98, 104.4, 'dance', (0, 141), None, 0, 'chorus2'), S(104.4, 112, 'walk', (0, 141), (0, 153.5), None, 'verse'), S(112, 123, 'walk', (0, 153.5), (-17.5, 168), None, 'verse'),
        S(123, 127, 'walk', (-17.5, 168), (-24.3, 165.2), None, 'walk'), S(127, 139, 'hold', (-24.3, 165.2), None, 0, 'wine'), S(139, 141, 'walk', (-24.3, 165.2), (-27.5, 168.5), None, 'walk'), S(141, 146.5, 'dance', (-27.5, 168.5), None, 90, 'fan'),
        S(146.5, 150.5, 'walk', (-55, 168.5), (-59.4, 171.5), None, 'verse'), S(150.5, 154.5, 'walk', (-59.4, 171.5), (-59.9, 177.0), None, 'verse'), S(154.5, 159, 'hold', (-59.9, 177.1), None, 90, 'curtain'), S(159, 163, 'walk', (-59.9, 177.1), (-59.4, 169.3), None, 'verse'),
        S(163, 166.5, 'walk', (-59.4, 169.3), (-67.0, 168.4), None, 'verse'), S(166.5, 171.6, 'walk', (-67.0, 168.4), (-70.8, 168.2), None, 'cast'), S(171.6, 190, 'dance', (-50, 168), None, 90, 'chorus'), S(190, 199, 'walk', (-50, 168), (-58.2, 168.3), None, 'cast'),
        S(199, 216.5, 'dance', (-58.2, 168.3), None, 90, 'chorus2'), S(216.5, 242, 'hold', (-58.2, 168.3), None, 90, 'final')]
for i, sg in enumerate(SEGS):
    if sg['kind'] == 'walk':
        pv = SEGS[i - 1] if i else None; nx = SEGS[i + 1] if i + 1 < len(SEGS) else None; sg['ein'] = not (pv and pv['kind'] == 'walk' and np.allclose(pv['pb'], sg['pa'])); sg['eout'] = not (nx and nx['kind'] == 'walk' and np.allclose(sg['pb'], nx['pa']))
        u = np.linspace(0, 1, 401); a = 0.14; v = np.ones_like(u)
        if sg['ein']: v = v * np.minimum(1, u / a)
        if sg['eout']: v = v * np.minimum(1, (1 - u) / a)
        v = np.maximum(v, 0.02); c = np.cumsum(v); c = (c - c[0]) / (c[-1] - c[0]); sg['u'] = u; sg['c'] = c; sg['v'] = v / np.mean(v); d = sg['pb'] - sg['pa']; sg['len'] = np.linalg.norm(d); sg['yawh'] = np.arctan2(-d[0], -d[1])
def seg_at(t):
    for sg in SEGS:
        if sg['t0'] <= t < sg['t1']: return sg
    return SEGS[-1]
def root_at(t):
    sg = seg_at(t); w = (t - sg['t0']) / (sg['t1'] - sg['t0'])
    if sg['kind'] == 'walk':
        f = np.interp(w, sg['u'], sg['c']); sp = np.interp(w, sg['u'], sg['v']) * sg['len'] / (sg['t1'] - sg['t0']); d = sg['pb'] - sg['pa']; p = sg['pa'] + d * f; dd = d / max(np.linalg.norm(d), 1e-6)
        return p, dd * sp, sg['yawh'], sg, w
    p = sg['pa'].copy() if sg['kind'] != 'sit' else sg['pa'] + (sg['pb'] - sg['pa']) * sm((t - sg['t0'] - 0.4) / 1.5)
    return p, np.zeros(2), D2R * (sg['yaw'] if sg['yaw'] is not None else 0.0), sg, w
DIST = np.zeros(int(DUR * FPS) + 50)
for i in range(1, len(DIST)):
    _, v, _, _, _ = root_at(i / FPS); DIST[i] = DIST[i - 1] + np.linalg.norm(v) / FPS
def gy_fn(t):
    def gy(x, z):
        if t >= 171.4 and -61 <= x <= -23 and 150 <= z <= 186: return 26.0
        if z >= 138 and abs(x) < 125: return Y1
        if -78 <= x <= -63 and 158 <= z <= 180 and t > 100: return Y1
        if -61 <= x <= -23 and 150 <= z <= 186: return Y1
        if -20 <= x <= 20 and 150 <= z <= 196: return Y1
        if abs(x) < 15 and 122 <= z < 138: return Y0 + 0.25 * np.clip(np.floor((z - 122) / 0.9) + 1, 0, 16)
        return Y0
    return gy

# ---------------------------------------------------------------- arm poses (right arm; left mirrored)
POSE = dict(
    rest=dict(d=(0.2, -1.0, 0.05), ext=0.97, fd=(0.0, -0.7, 0.6), palm=(-1, 0, 0), curl=0.3, pole=(0.5, -0.4, -0.6)),
    chest=dict(d=(-0.1, -0.45, 0.9), ext=0.78, fd=(-0.5, 0.6, 0.6), palm=(0.0, 0.3, -0.9), curl=0.3, pole=(0.5, -0.9, -0.2)),
    open=dict(d=(1.0, 0.15, 0.35), ext=0.98, fd=(1, 0.1, 0.3), palm=(0, 1, 0.2), curl=0.12, pole=(0.3, -1, -0.3)),
    reach=dict(d=(0.15, 0.05, 1.0), ext=0.98, fd=(0, 0, 1), palm=(0, 1, 0), curl=0.1, pole=(0.4, -1, -0.2)),
    up=dict(d=(0.45, 0.9, 0.25), ext=0.98, fd=(0.3, 1, 0.2), palm=(-0.8, 0.1, 0.6), curl=0.15, pole=(0.8, -0.3, -0.5)),
    hip=dict(d=(0.85, -0.65, 0.0), ext=0.6, fd=(-0.6, -0.5, 0.3), palm=(-0.3, 0.2, -0.9), curl=0.6, pole=(1, 0, -0.3)),
    mic=dict(d=(0.1, 0.05, 0.95), ext=0.58, fd=(-0.2, 0.95, 0.2), palm=(-0.9, 0.2, 0.3), curl=0.7, pole=(0.5, -0.8, 0.0)),
    down_out=dict(d=(0.7, -0.75, 0.35), ext=0.97, fd=(0.6, -0.5, 0.6), palm=(0, -1, 0), curl=0.2, pole=(0.5, -0.8, -0.3)),
    heart=dict(d=(-0.3, -0.3, 0.95), ext=0.7, fd=(-0.8, 0.3, 0.5), palm=(0, 0.4, -0.9), curl=0.3, pole=(0.6, -0.9, 0.0)),
    wave=dict(d=(0.6, 0.7, 0.4), ext=0.98, fd=(0.1, 1, 0), palm=(0, 0, 1), curl=0.1, pole=(0.8, -0.4, -0.4)),
    lap=dict(d=(-0.05, -0.8, 0.6), ext=0.7, fd=(-0.3, 0, 1), palm=(0, -1, 0.2), curl=0.3, pole=(0.7, -0.5, -0.4)),
    cast=dict(d=(0.35, 0.3, 0.9), ext=0.92, fd=(0.2, 0.6, 0.9), palm=(-0.8, 0.3, 0.2), curl=0.75, pole=(0.7, -0.7, -0.2)),
    hold=dict(d=(0.15, -0.2, 0.9), ext=0.62, fd=(-0.1, 0.5, 0.9), palm=(-0.9, 0.2, 0.2), curl=0.7, pole=(0.5, -0.9, -0.2)))
PAIRS = dict(verse=[('rest', 'rest'), ('rest', 'chest'), ('mic', 'rest'), ('rest', 'reach'), ('chest', 'heart'), ('down_out', 'down_out'), ('open', 'rest')],
             chorus=[('open', 'open'), ('up', 'hip'), ('hip', 'up'), ('reach', 'reach'), ('heart', 'heart'), ('up', 'up'), ('wave', 'open'), ('down_out', 'up')],
             chorus2=[('up', 'up'), ('open', 'open'), ('reach', 'wave'), ('hip', 'hip'), ('heart', 'open'), ('wave', 'up'), ('down_out', 'down_out'), ('open', 'up')])
def mirror(p): q = dict(p); q['d'] = (-p['d'][0], p['d'][1], p['d'][2]); q['fd'] = (-p['fd'][0], p['fd'][1], p['fd'][2]); q['palm'] = (-p['palm'][0], p['palm'][1], p['palm'][2]); q['pole'] = (-p['pole'][0], p['pole'][1], p['pole'][2]); return q
def blend(a, b, w):
    o = {}
    for k in ('d', 'fd', 'palm', 'pole'): o[k] = tuple(np.array(a[k], float) * (1 - w) + np.array(b[k], float) * w)
    o['ext'] = a['ext'] * (1 - w) + b['ext'] * w; o['curl'] = a['curl'] * (1 - w) + b['curl'] * w; return o
def gesture_pair(t, style, shift=0):
    pool = PAIRS.get(style, PAIRS['verse']); b = bt(t) / 2.0 + shift; k = int(np.floor(b)); w = sm((b - k) / 0.55)
    ph = lambda kk: pool[(kk * 5 + kk // 3) % len(pool)]
    (l0, r0), (l1, r1) = ph(k), ph(k + 1); return blend(mirror(POSE[l0]), mirror(POSE[l1]), w), blend(POSE[r0], POSE[r1], w)
def swing(t, side):
    ph = 2 * np.pi * DIST[min(int(t * FPS), len(DIST) - 1)] / 1.35; s = np.sin(ph) * (1 if side == 'R' else -1); p = dict(POSE['rest']); p['d'] = (0.15, -1.0, 0.5 * s); p['ext'] = 0.97; p['curl'] = 0.3
    return p if side == 'R' else mirror(p)

# ---------------------------------------------------------------- face
def aud(t, arr):
    x = t * FPS; i = int(np.clip(np.floor(x), 0, len(arr) - 2)); w = x - i; return arr[i] * (1 - w) + arr[i + 1] * w
RB = np.random.default_rng(3); BLINKS = np.cumsum(RB.uniform(2.2, 5.0, 100)) + 1.0
def face(t, style, e_boost=1.0):
    tt = t + 1 / FPS; e = np.mean([aud(tt + o, VE) for o in (-0.04, 0.0, 0.04)]); f1 = aud(tt, VF1); f2 = aud(tt, VF2)
    e = float(np.clip(e * 1.55, 0, 1)); e = 0.0 if e < 0.06 else e ** 0.62
    jaw = e * (0.38 + 0.62 * np.clip((f1 - 380) / 420, 0, 1)); wide = float(np.clip((f2 - 1650) / 650, -1, 1)) * e; rnd = float(np.clip((1350 - f2) / 450, 0, 1)) * e * float(f1 < 620)
    k = np.searchsorted(BLINKS, t); bl = 0.0
    if k < len(BLINKS) and BLINKS[k] - t < 0.16: bl = 1 - abs((BLINKS[k] - t) / 0.08 - 1)
    elif k > 0 and t - BLINKS[k - 1] < 0.16: bl = 1 - abs((t - BLINKS[k - 1]) / 0.08 - 1)
    sm_ = 0.4 + (0.3 if style.startswith('chorus') else 0.0) + 0.1 * np.sin(t * 0.7)
    return dict(jaw=float(min(1.0, jaw * 1.3)), wide=float(wide), round=float(rnd), blink=float(np.clip(bl, 0, 1)), smile=float(sm_ * (1 - 0.5 * jaw)), brow=float(0.35 * e + 0.2 * (style.startswith('chorus'))), inner=0.0), e

# ---------------------------------------------------------------- camera shots
Sh = lambda t0, t1, mode, a, b, tgt, fov, contact=0.0: dict(t0=t0, t1=t1, mode=mode, a=a, b=b, tgt=tgt, fov=fov, contact=contact)
ab = 'abs'; rl = 'rel'
SHOTS = [
    Sh(0, 3.43, ab, (-70, 30, -200), (-40, 36, -190), ('pt', 0, 70, 250), (38, 34)), Sh(3.43, 8.57, ab, (-14, 9.5, -100), (-4, 10, -92), ('pt', 0, 24, 60), (46, 40)),
    Sh(8.57, 13.0, rl, (172, 5.5, 1.5), (166, 4.2, 1.5), 'head', (42, 40)), Sh(13, 16.5, rl, (-35, 4.0, 1.2), (-20, 3.2, 1.2), 'chest', 40, 0.4), Sh(16.5, 20.8, rl, (95, 3.2, 1.3), (65, 3.0, 1.3), 'chest', 40),
    Sh(20.8, 27.7, rl, (-25, 4.5, 1.3), (10, 3.0, 1.3), 'chest', 38, 0.6), Sh(27.7, 31.1, rl, (110, 5.0, 1.0), (100, 5.0, 1.2), 'body', 45), Sh(31.1, 34.5, rl, (20, 2.2, 1.5), (0, 1.6, 1.5), 'head', 30, 1),
    Sh(34.5, 39, rl, (175, 6.0, 2.0), (165, 5.0, 1.8), 'body', 45), Sh(39, 42.4, rl, (-20, 4.5, 1.4), (0, 3.5, 1.4), 'chest', 38, 0.7), Sh(42.4, 45.8, rl, (40, 4.0, 1.3), (85, 4.0, 1.3), 'chest', 36), Sh(45.8, 48.2, rl, (10, 1.8, 1.5), (0, 1.4, 1.5), 'head', 28, 1),
    Sh(48.2, 51.6, rl, (-30, 5.0, 1.4), (-20, 4.0, 1.4), 'body', 42, 0.5), Sh(51.6, 55, rl, (100, 6.0, 1.0), (130, 6.0, 1.0), 'body', 40), Sh(55, 58, rl, (0, 2.6, 1.4), (0, 2.0, 1.4), 'head', 32, 1),
    Sh(58, 61.4, ab, (-90, 8.6, 99.5), (-87, 8.8, 98.2), 'head', 36, 0.5), Sh(61.4, 66, ab, (-62.5, 8.7, 96.4), (-63.5, 8.7, 96.3), 'chest', 46),
    Sh(66, 69.4, rl, (-30, 4.0, 1.3), (-10, 4.0, 1.3), 'body', 40, 0.4), Sh(69.4, 72.8, rl, (90, 3.2, 1.2), (80, 3.0, 1.2), 'chest', 40), Sh(72.8, 76.2, rl, (-20, 2.4, 1.45), (-20, 1.8, 1.45), 'head', 32, 0.6),
    Sh(76.2, 79.6, rl, (50, 1.5, 1.5), (20, 1.2, 1.5), 'head', 30), Sh(79.6, 83, rl, (-10, 1.5, 1.55), (-8, 1.3, 1.55), 'head', 28, 1), Sh(83, 86.4, rl, (130, 5.0, 1.2), (115, 5.0, 1.2), 'body', 42),
    Sh(86.4, 89.8, ab, (-92.5, 8.6, 108.5), (-93.5, 8.4, 109.5), ('pt', -98.5, 7.9, 112), 38, 0.5), Sh(89.8, 92.8, ab, (-96.2, 8.2, 113.4), (-96.6, 8.15, 113.0), ('pt', -99.1, 8.05, 112), 30, 1),
    Sh(92.8, 96.2, rl, (165, 6.2, 1.9), (150, 5.4, 1.7), 'body', 40), Sh(96.2, 98, rl, (-30, 5.5, 0.8), (-20, 5.0, 0.8), 'body', 48), Sh(98, 101.4, rl, (0, 4.2, 1.0), (-15, 3.2, 1.0), 'chest', 40, 0.8),
    Sh(101.4, 104, rl, (-60, 4.0, 1.3), (60, 4.0, 1.3), 'chest', 36), Sh(104, 106.5, rl, (160, 5.0, 1.8), (175, 5.0, 1.8), 'body', 42),
    Sh(106.5, 110, rl, (170, 4.5, 1.6), (165, 4.5, 1.6), 'body', 42), Sh(110, 113.4, ab, (-3, 14.5, 186), (-1, 14.5, 185), 'body', 42), Sh(113.4, 116.9, rl, (-40, 3.8, 1.3), (-10, 3.8, 1.3), 'chest', 38, 0.5),
    Sh(116.9, 120.3, rl, (100, 4.0, 1.4), (80, 4.0, 1.4), 'chest', 40), Sh(120.3, 123.7, rl, (0, 2.2, 1.5), (0, 1.8, 1.5), 'head', 30, 1), Sh(123.7, 127.1, rl, (28, 5.6, 1.5), (14, 5.2, 1.4), 'chest', 40),
    Sh(127.1, 130.5, ab, (-29.5, 12.9, 169.0), (-28.5, 12.9, 168.0), ('pt', -24.3, 12.3, 164.9), 34), Sh(130.5, 133.9, ab, (-28.2, 12.7, 161.6), (-27.8, 12.8, 162.2), ('pt', -24.3, 12.4, 164.9), 30), Sh(133.9, 137.3, rl, (5, 1.5, 1.55), (0, 1.2, 1.55), 'head', 28, 0.7), Sh(137.3, 141, rl, (100, 3.5, 1.2), (110, 3.5, 1.2), 'body', 40),
    Sh(141, 142.4, rl, (-20, 3.8, 1.2), (20, 3.0, 1.2), 'chest', 38, 0.6), Sh(142.4, 145.8, rl, (32, 3.6, 1.0), (62, 3.4, 1.0), 'chest', 36), Sh(145.8, 148.6, rl, (0, 2.0, 1.5), (0, 1.6, 1.5), 'head', 30, 1),
    Sh(148.6, 152.6, rl, (170, 4.5, 1.5), (165, 4.0, 1.5), 'body', 42), Sh(152.6, 156, rl, (-35, 3.2, 1.4), (-30, 2.8, 1.4), 'chest', 38), Sh(156, 159.4, rl, (45, 2.2, 1.45), (30, 2.0, 1.45), 'head', 32, 0.6),
    Sh(159.4, 162.8, rl, (150, 4.2, 1.6), (162, 3.6, 1.5), 'chest', 38, 0.3), Sh(162.8, 166.2, rl, (170, 4.5, 1.2), (150, 4.5, 1.2), 'body', 42), Sh(166.2, 169.6, rl, (170, 3.5, 1.5), (160, 2.8, 1.5), 'head', 34), Sh(169.6, 171.6, rl, (170, 4.0, 1.0), (170, 8.0, 5.0), 'body', 36),
    Sh(171.6, 175, rl, (-20, 4.5, 1.3), (10, 3.2, 1.3), 'chest', 38, 0.6), Sh(175, 178.5, rl, (100, 4.0, 1.0), (60, 4.0, 1.0), 'chest', 40), Sh(178.5, 181.9, rl, (0, 2.0, 1.5), (0, 1.6, 1.5), 'head', 30, 1), Sh(181.9, 185.3, rl, (-80, 4.2, 1.2), (80, 4.2, 1.2), 'chest', 36),
    Sh(185.3, 188.7, rl, (25, 6.0, 3.0), (-25, 6.0, 3.0), 'body', 42, 0.3), Sh(188.7, 192.2, rl, (175, 4.0, 1.4), (170, 4.0, 1.4), 'body', 38), Sh(192.2, 195.6, rl, (10, 1.6, 1.5), (0, 1.4, 1.5), 'head', 26, 1), Sh(195.6, 199, rl, (-60, 3.2, 0.5), (-20, 3.2, 0.5), 'chest', 42),
    Sh(199, 202.4, rl, (150, 3.5, 1.3), (140, 3.5, 1.3), 'chest', 38), Sh(202.4, 205.8, rl, (60, 3.8, 1.3), (-60, 3.8, 1.3), 'chest', 36), Sh(205.8, 209.2, rl, (0, 2.4, 1.5), (0, 1.8, 1.5), 'head', 28, 1), Sh(209.2, 212.7, rl, (165, 5.0, 1.5), (165, 8.0, 3.0), 'body', 40),
    Sh(212.7, 216.1, rl, (-20, 3.0, 1.4), (-15, 2.6, 1.4), 'chest', 38, 0.7), Sh(216.1, 219.5, rl, (10, 1.4, 1.55), (5, 1.25, 1.55), 'head', 26, 1), Sh(219.5, 231, rl, (180, 4.0, 1.4), (178, 14.0, 6.0), 'body', 40), Sh(231, 242, ab, (-30, 40, 60), (-10, 50, 70), ('pt', 0, 60, 250), (40, 36))]
BOUNDS = [(104.4, 123.9, (-19.4, 19.4, 150.8, 195.2, 12.0, 31.0)), (123.9, 159.4, (-60.3, -23.4, 150.8, 185.5, 12.0, 22.5)), (159.4, 166.2, (-61.0, -23.4, 150.8, 185.5, 12.0, 22.5)), (166.2, 171.6, (-100, -63.5, 150, 190, 12.0, 40.0)), (171.6, 242, (-110, -24.5, 146.0, 190.0, 27.2, 70.0)), (61.4, 66, (-75.5, -58.5, 95.4, 100.6, 8.0, 13.0))]
def bounds_at(t):
    for a, b, bb in BOUNDS:
        if a <= t < b: return bb
    return None
def shot_at(t):
    for s in SHOTS:
        if s['t0'] <= t < s['t1']: return s
    return SHOTS[-1]

# ---------------------------------------------------------------- director
def T4(p, R=None): M = np.eye(4); M[:3, 3] = p; M[:3, :3] = np.eye(3) if R is None else R; return M
B_REST = np.array([-24.45, Y1 + 0.94, 164.55]); G_REST = np.array([-24.0, Y1 + 0.94, 164.55]); R_REST = np.array([-87.95, 8.0, 104.5]); C_REST = np.array([-23.85, Y1 + 0.94, 164.0])
CASTS = [(165.0, 168.0, 0.6), (168.0, 171.6, 1.0), (172, 176, 0.8), (180, 186, 1.0), (190, 194, 0.8), (199, 206, 1.1), (210, 216.5, 1.3)]
class Director:
    def __init__(s):
        s.perf = anim.Performer(CH); s.yaw = None; s.lastp = None; s.probe = None; s.tips = []; s.attach = {}
    def ctrl(s, t, cam_pos):
        p, vel, yaw_t, sg, w = root_at(t); style = sg['style']; gy = gy_fn(t); kind = sg['kind']; c = dict(gy=gy)
        if s.lastp is not None and np.linalg.norm(p - s.lastp) > 2.2: s.perf.warm(); s.yaw = None
        s.lastp = p.copy()
        if s.yaw is None: s.yaw = yaw_t
        d = angdiff(yaw_t, s.yaw); s.yaw += np.clip(d, -3.2 / FPS, 3.2 / FPS) if kind != 'sit' else np.clip(d, -4.0 / FPS, 4.0 / FPS)
        b = bt(t); yaw_off = 0.0; ro = np.zeros(2); bob = 0.0; torso = [3.0 * np.sin(t * 0.8), 2.0 * np.sin(t * 0.55), 4.0 * np.sin(t * 0.37)]; head = [0, 0, 0]; hips = [0.0, 0.0]; sway = 0.0
        e = face(t, style)[1]
        if kind == 'walk' and np.linalg.norm(vel) > 0.2:
            ph = 2 * np.pi * DIST[min(int(t * FPS), len(DIST) - 1)] / 1.35; torso = [4.0, 2.0, 7.0 * np.sin(ph)]; hips = [-6.0 * np.sin(ph), 2.5 * np.sin(ph)]; head = [2 * np.sin(2 * ph), 4.0 * np.sin(ph + 1), 0]; bob = 0.014 * np.cos(2 * ph)
        if style in ('chorus', 'chorus2', 'fan'):
            amp = 1.0 if style != 'fan' else 0.6; k = np.sin(2 * np.pi * b / 4); ro = np.array([0.38 * k, 0.12 * np.sin(2 * np.pi * b / 2 + 1.0)]) * amp; yaw_off = 0.4 * np.sin(2 * np.pi * b / 8) * amp
            bar = int(b // 16); r16 = b % 16
            if style != 'fan' and bar % 2 == 1 and r16 >= 12: yaw_off += 2 * np.pi * sm((r16 - 12) / 3.2)
            bob = 0.024 * np.cos(2 * np.pi * b) - 0.01; sway = 0.03 * k; torso = [6 + 5 * np.sin(2 * np.pi * b / 2), 9 * k, 14 * np.sin(2 * np.pi * b / 4 + 1)]; head = [4 * np.sin(2 * np.pi * b / 2 + 0.5) - 2, 10 * np.sin(2 * np.pi * b / 8), 6 * k]; hips = [10 * np.sin(2 * np.pi * b / 4 + 0.6), 5 * k]
        if style in ('idle', 'final', 'cast'): bob = 0.006 * np.sin(t * 1.6); head = [2 * np.sin(t * 0.5), 6 * np.sin(t * 0.3), 3 * np.sin(t * 0.41)]
        R0 = RY(s.yaw + yaw_off); pp = p + (R0 @ np.array([ro[0], 0, -ro[1]]))[[0, 2]]
        head[0] += 4.0 * e * np.sin(b * 2.2) - 1.0 * e
        c.update(p=pp, yaw=s.yaw + yaw_off, vel=vel, bob=bob, sway=sway, torso=torso, head=head, hips=hips)
        # arms
        if style in ('chorus', 'chorus2'): aL, aR = gesture_pair(t, style)
        elif kind == 'walk' and np.linalg.norm(vel) > 0.3 and style in ('walk',): aL, aR = swing(t, 'L'), swing(t, 'R')
        elif style == 'verse' and kind == 'walk':
            gl, gr = gesture_pair(t, 'verse'); ww = sm(np.sin(t * 0.55) * 2.0); aL, aR = blend(swing(t, 'L'), gl, 0.45 * ww), blend(swing(t, 'R'), gr, 0.8 * ww)
        elif style == 'cast' and kind == 'walk': aL, aR = swing(t, 'L'), blend(POSE['rest'], POSE['cast'], sm((t - 165) / 1.5))
        elif style == 'fan': gl, gr = gesture_pair(t, 'chorus'); aL = gl; aR = blend(POSE['hold'], POSE['up'], 0.5 + 0.5 * np.sin(b * 1.7))
        elif style == 'final': aL = mirror(blend(POSE['rest'], POSE['open'], 0.3)); aR = POSE['cast'] if t < 225 else blend(POSE['cast'], POSE['up'], sm((t - 225) / 3))
        else: aL = mirror(POSE['rest']); aR = POSE['rest']
        if style in ('cast',) or (style in ('chorus', 'chorus2') and t > 171):
            aR = blend(aR, POSE['cast'], 0.65 + 0.35 * np.sin(b * 1.3)) if any(a <= t < bb for a, bb, _ in CASTS) else aR
        c['armL'], c['armR'] = aL, aR
        c['face'], _ = face(t, style); look_ = np.array([pp[0], gy(*pp) + 1.5, pp[1]]) + R0 @ np.array([0, 0, -4.0])
        c['look'] = look_; c['look_w'] = 1.0
        # special sequences
        S_ = dict(sit=None)
        if style == 'rose': s._rose(t, c, pp, R0)
        if style == 'sit' or (kind == 'sit'): s._sit(t, c, sg, p, R0)
        if style == 'wine': s._wine(t, c, pp, R0)
        if style == 'curtain': s._curtain(t, c, pp, R0)
        if style == 'verse' and 74 <= t < 92.8 and t > 81: c['armR'] = POSE['hold']
        if 107.2 <= t < 109.2: s._doors(t, c, pp)
        c['gy'] = gy; return c
    def _rose(s, t, c, pp, R0):
        hd = s.probe['head'] if s.probe is not None else np.array([pp[0], 8.5, pp[1]])
        if t < 76.3: c['armR'] = dict(POSE['reach'], w=R_REST + [0, 0.1, 0.0], ext=1.0); c['torso'] = [14 * sm((t - 74) / 1.5), 0, 0]; c['head'] = [8, 0, 0]
        elif t < 77.4: c['armR'] = dict(POSE['hold'], w=R_REST + (np.array([0.0, 0.15, 0.2]) - np.array([0.0, 0.1, 0.0])) * sm((t - 76.3) / 1.1) + [0, 0.1, 0])
        else:
            tgt = np.array([hd[0], hd[1], hd[2]]) + R0 @ np.array([0.03, -0.37, -0.15]); c['armR'] = dict(POSE['hold'], w=tgt); k = sm((t - 77.4) / 1.0) * (1 - sm((t - 80.4) / 1.0)); c['head'] = [18 * k, -6 * k, 8 * k]; c['torso'] = [6 * k, 0, 0]
        c['look'] = hd + R0 @ np.array([0, -0.2, -0.3]); c['face']['smile'] = 0.6
    def _sit(s, t, c, sg, p, R0):
        k = sm((t - sg['t0'] - 0.3) / 1.4); seat = np.array([-99.1, Y0 + 0.58, 112.0]); pos = np.array([p[0], 0, p[1]])
        st = Y0 + 1.015; hips = np.array([p[0], st + (seat[1] - st) * k, p[1]]); fwd = np.array([1.0, 0, 0]); sf = [np.array([seat[0] + 0.42, Y0, 112.0 + sd * 0.11]) for sd in (-1, 1)]
        ap = [pos + np.array([0.0, 0, 0]) + np.array([np.cos(s.yaw), 0, -np.sin(s.yaw)]) * sd * 0.115 for sd in (-1, 1)]
        c['sit'] = dict(hips=hips, feet=[((1 - k) * ap[i][0] + k * sf[i][0], (1 - k) * ap[i][2] + k * sf[i][2], Y0, -np.pi / 2) for i in range(2)])
        c['armL'] = mirror(POSE['lap']); c['armR'] = POSE['hold'] if t < 92.8 else POSE['lap']; c['torso'] = [4, 3 * np.sin(t), 5 * np.sin(t * 0.4)]; c['look'] = np.array([-90, 8.5, 112]); c['look_w'] = 0.8; c['bob'] = 0.0
    def _wine(s, t, c, pp, R0):
        hd = s.probe['head'] if s.probe is not None else np.array([pp[0], 8.5, pp[1]]); gp = G_REST
        if t < 129.0: c['armR'] = dict(POSE['reach'], w=B_REST + [0, 0.12, 0.0], ext=1.0); c['torso'] = [16 * sm((t - 127) / 1.2), 0, 0]
        elif t < 130.6: c['armR'] = dict(POSE['hold'], w=B_REST + [0.0, 0.2, 0.08] * np.array([sm((t - 129) / 1.2)] * 3)); c['armL'] = mirror(dict(POSE['reach'], w=G_REST + [0, 0.06, 0], ext=1.0)); c['torso'] = [12, 0, 0]
        elif t < 134.4:
            gch = pp.copy(); chest = np.array([pp[0], Y1 + 1.0, pp[1]]) + R0 @ np.array([-0.05, 0, -0.34]); c['armL'] = mirror(dict(POSE['hold'], w=chest)); c['armR'] = dict(POSE['hold'], w=chest + R0 @ np.array([0.12, 0.2, -0.06])); c['head'] = [14, -8, 0]; c['torso'] = [8, 0, 0]
        elif t < 137.0:
            mo = np.array([hd[0], hd[1] - 0.06, hd[2]]) + R0 @ np.array([0.0, 0, -0.2]); k = sm((t - 134.4) / 1.0) * (1 - sm((t - 136.0) / 1.0)); c['armL'] = mirror(dict(POSE['hold'], w=np.array([pp[0], Y1 + 1.0, pp[1]]) * (1 - k) + mo * k + R0 @ np.array([-0.05, 0, -0.3]) * (1 - k)))
            c['armR'] = dict(POSE['hold'], w=B_REST + [0, 0.12, 0] if t > 135.2 else np.array([pp[0], Y1 + 1.0, pp[1]]) + R0 @ np.array([0.1, 0.0, -0.3])); c['head'] = [-10 * k, 0, 6 * k]
        else: c['armL'] = mirror(dict(POSE['reach'], w=G_REST + [0, 0.06, 0.0], ext=1.0)); c['torso'] = [10, 0, 0]
        c['look'] = (hd + R0 @ np.array([0, -0.3, -0.5])) if t < 134 else hd + R0 @ np.array([0, 0.0, -2.0])
    def _curtain(s, t, c, pp, R0):
        k = sm((t - 154.7) / 1.4); edge = np.array([-60.7, Y1 + 1.5, 178.0]); c['armL'] = mirror(dict(POSE['reach'], w=edge + [0, 0, 0.5 * k], ext=1.0)); c['armR'] = dict(POSE['reach'], w=edge - [0, 0, 0.5 * k], ext=1.0)
        c['torso'] = [8 * (1 - k * 0.5), 0, 0]; c['look'] = np.array([-61, Y1 + 2, 178]); c['look_w'] = 0.9
    def _doors(s, t, c, pp):
        a = sm((t - 107.2) / 1.0) * (1 - sm((t - 108.4) / 1.0)); ang = s.door_ang(t, 'portal'); fp = [np.array([-5, Y1 + 1.2, 148.5]) + np.array([np.cos(-ang) * 4.6, 0, -np.sin(-ang) * 4.6]), np.array([5, Y1 + 1.2, 148.5]) + np.array([-np.cos(ang) * 4.6, 0, np.sin(ang) * 4.6])]
        if a > 0.02: c['armL'] = blend(c['armL'], mirror(dict(POSE['reach'], w=fp[0], ext=1.0)), a) if False else mirror(dict(POSE['reach'], w=fp[0], ext=1.0)); c['armR'] = dict(POSE['reach'], w=fp[1], ext=1.0)
    @staticmethod
    def door_ang(t, which):
        if which == 'portal': return sm((t - 107.4) / 2.6) * 100 * D2R
        return sm((t - 161.0) / 2.6) * 96 * D2R

    # ---- props / camera / lights / vfx
    def grip(s, side):
        pr = s.probe[side]; f0 = s.perf.fdir0[side]; return pr['wrist'] + pr['R'] @ f0 * 0.05, pr['R']
    def props(s, t, pal, vis):
        def put(name, M4, on=True):
            if not on: return
            bi = PR[name]['bone']; pal[bi, :3, :4] = M4[:3, :4]; vis[PR[name]['obj']] = 1
        def held(name, side, gh, tilt=None, grab=None, rest=None, t_grab=0.0):
            gp, R = s.grip(side); up = np.eye(3) if tilt is None else tilt; M = T4(gp - up @ np.array([0, gh, 0]), up)
            if rest is not None:
                k = sm((t - t_grab) / 0.3); M[:3, 3] = (rest - up @ np.array([0, gh, 0])) * (1 - k) + M[:3, 3] * k if k < 1 else M[:3, 3]
            put(name, M); return M
        probe = s.probe; info = dict(flames=[], lights=[], wand=None)
        if probe is None: return info
        # bottle / glass / candle / rose
        if 127 <= t < 139:
            if t < 129.0: put('bottle', T4(B_REST))
            elif t < 135.4:
                tl = RX(-105 * D2R * sm((t - 131.0) / 1.0) * (1 - sm((t - 133.8) / 0.8))) if 131.0 < t < 134.6 else np.eye(3)
                held('bottle', 'right', 0.13, tilt=tl, rest=B_REST, t_grab=129.0)
            else: put('bottle', T4(B_REST))
            if t < 130.4: put('glass', T4(G_REST))
            elif t < 138.0: held('glass', 'left', 0.07, rest=G_REST, t_grab=130.4)
            else: put('glass', T4(G_REST))
        if 112 <= t < 127:
            M = held('candle', 'left', 0.06); info['flames'].append(M[:3, 3] + [0, 0.285, 0]); info['lights'].append((*(M[:3, 3] + [0, 0.35, 0]), 2.6, 1.4, 0.5, 9.0))
        if 127 <= t < 140: put('candle', T4(C_REST)); info['flames'].append(C_REST + [0, 0.285, 0])
        if 74 <= t < 92.8:
            if t < 76.3: put('rose', T4(R_REST))
            else: held('rose', 'right', 0.1, rest=R_REST, t_grab=76.3)
        # fan
        if 141 <= t < 154.5:
            gp, R = s.grip('right'); Rg = R @ anim.RX(-np.pi / 2) @ anim.RZ(0.0); open_ = sm((t - 141) / 1.2) * (0.78 + 0.22 * np.sin(bt(t) * 2.0)) if t < 152 else 1 - sm((t - 152) / 1.2)
            M = T4(gp - Rg @ np.array([0, 0.03, 0]), Rg); put('fan', M)
            for i in range(9):
                a = (i - 4) * 0.19 * open_; Mi = M.copy(); Mi[:3, :3] = M[:3, :3] @ anim.RZ(a); pal[PR['fan']['blades'] + i, :3, :4] = Mi[:3, :4]
        # doors
        for nm, hinge, sgn in (('portalL', (-5, Y1, 148.5), 1), ('portalR', (5, Y1, 148.5), -1)):
            ang = s.door_ang(t, 'portal'); R = RY(-ang) if nm == 'portalL' else RY(np.pi + ang); put(nm, T4(hinge, R))
        ang = s.door_ang(t, 'balcony')
        put('balconyS', T4((-62.0, Y1, 165.8), RY(-np.pi / 2 - ang))); put('balconyN', T4((-62.0, Y1, 170.2), RY(np.pi / 2 + ang)))
        k = sm((t - 154.9) / 2.8); sc_ = 1 - 0.8 * k; zs = 1 + 1.6 * k
        put('curtainS', T4((-60.8, Y1 + 10.9, 175.8), RY(-np.pi / 2) @ np.diag([sc_, 1, zs]))); put('curtainN', T4((-60.8, Y1 + 10.9, 180.2), RY(np.pi / 2) @ np.diag([sc_, 1, zs])))
        # wand
        if t >= 163.0:
            gp, R = s.grip('right'); Rg = R @ anim.RX(-np.pi / 2) @ anim.RX(0.6); M = T4(gp - Rg @ np.array([0, 0.07, 0]), Rg); put('wand', M); tip = M[:3, 3] + Rg @ np.array([0, 0.39, 0]); info['wand'] = tip
        return info
    def camera(s, t, pp, yaw, gy):
        sh = shot_at(t); u = np.clip((t - sh['t0']) / (sh['t1'] - sh['t0']), 0, 1); e = u * u * (3 - 2 * u) * 0.6 + u * 0.4
        sit = 88.0 <= t < 92.8; base = gy(*pp)
        tg = sh['tgt']; hts = dict(head=1.52, chest=1.28, body=0.95, feet=0.1)
        if sit: hts = dict(head=1.1, chest=0.88, body=0.62, feet=0.1)
        tp = np.array(tg[1:], float) if isinstance(tg, tuple) else np.array([pp[0], base + hts[tg], pp[1]])
        fov = sh['fov'][0] + (sh['fov'][1] - sh['fov'][0]) * e if isinstance(sh['fov'], tuple) else sh['fov']
        if sh['mode'] == 'abs': cp = np.array(sh['a'], float) * (1 - e) + np.array(sh['b'], float) * e
        else:
            az = sh['a'][0] + (sh['b'][0] - sh['a'][0]) * e; dist = sh['a'][1] + (sh['b'][1] - sh['a'][1]) * e; hh = sh['a'][2] + (sh['b'][2] - sh['a'][2]) * e; ang = yaw + az * D2R
            fwd = np.array([-np.sin(ang), -np.cos(ang)]); cp = np.array([pp[0] + fwd[0] * dist, base + hh, pp[1] + fwd[1] * dist])
            if sit and hh < 1.5: cp[1] = base + hh * 0.85
        bb = bounds_at(t)
        if bb is not None and sh['mode'] != 'abs':
            def inside(q): return bb[0] <= q[0] <= bb[1] and bb[2] <= q[2] <= bb[3] and bb[4] <= q[1] <= bb[5]
            k = 0
            while not inside(cp) and k < 40: cp = tp + (cp - tp) * 0.94; k += 1
            cp = np.clip(cp, [bb[0], bb[4], bb[2]], [bb[1], bb[5], bb[3]])
        cp[1] = max(cp[1], float(terrain_h(cp[0], cp[2])) + 1.3) if cp[2] < 135 or abs(cp[0]) > 130 else cp[1]
        n_ = np.array([np.sin(t * 1.3) + 0.5 * np.sin(t * 2.9 + 1), np.sin(t * 1.1 + 2) + 0.5 * np.sin(t * 3.3), np.sin(t * 0.9 + 4)]) * 0.010
        return cp + n_, tp + n_ * 0.6, fov, sh
    def frame(s, t, emit=True):
        pal = np.zeros((NB, 3, 4)); pal[:, :3, :3] = np.eye(3); vis = np.zeros(NOBJ, np.uint8)
        p, vel, yaw_t, sg, w = root_at(t); yaw_guess = s.yaw if s.yaw is not None else yaw_t
        cp, tp, fov, sh = s.camera(t, p, yaw_guess, gy_fn(t))
        c = s.ctrl(t, cp)
        lk = np.asarray(c['look'], float)
        if sh['contact'] > 0 and sg['style'] not in ('rose', 'wine', 'curtain', 'sit'): lk = lk * (1 - sh['contact']) + (cp + np.array([0, -0.05, 0])) * sh['contact']
        c['look'] = lk
        pl, probe = s.perf.frame(c); s.probe = probe
        cp, tp, fov, sh = s.camera(t, c['p'], c['yaw'], c['gy'])
        pal[:CH['nb']] = pl; shown = t >= 8.0
        vis[CH['obj']] = 1 if shown else 0
        info = s.props(t, pal, vis)
        if not emit: return None
        e = look.env(t, 1.0 if (104.4 <= t < 163.0) else 0.0); e.update(look.grade(t))
        if 104.4 <= t < 163.0: e['P_EXPO'] = 1.42
        f = tp - cp; dist = float(np.linalg.norm(f)); f /= dist; A = 0.0 if (sh['mode'] == 'abs' and sh['t0'] < 4) else 0.00085 * max(50 - float(fov), 0)
        fadev = np.clip(t / 2.2, 0, 1) * np.clip((241.0 - t) / 4.0, 0, 1)
        e.update(P_CAMPOS=cp, P_CAMFWD=f, P_CAMUP=[0, 1, 0], P_FOV=fov, P_APERT=A, P_FOCUS=dist, P_FADE=float(fadev))
        pc = np.array([c['p'][0], c['gy'](*c['p']) + 1.0, c['p'][1]]); e.update(P_SH0C=pc, P_SH0R=float(np.clip(dist * 1.8 + 5, 8, 22)), P_SH1C=cp + f * 45, P_SH1R=float(np.clip(dist * 2.0 + 40, 60, 170)))
        # lights
        dusk = float(np.clip((10 - look.sun_elev(t)) / 10, 0, 1)); inside = 104.4 <= t < 163.0
        foc = cp + f * min(dist, 30); d = np.linalg.norm(LIGHTS[:, :3] - foc, axis=1) - LIGHTS[:, 6] * 0.5; sel = np.argsort(d)[:46]; L = []
        for i in sel:
            x = LIGHTS[i]; kf = 1.0 + (0.1 * np.sin(t * 13 + i * 1.7) + 0.06 * np.sin(t * 29 + i)) * (x[7] == 1); amp = (0.3 + 0.9 * dusk) if (x[7] == 0 and x[1] > Y0 - 1 and not inside) else 1.0
            if x[7] == 0: amp = 0.45 + 0.9 * dusk
            L.append((x[0], x[1], x[2], x[3] * kf * amp, x[4] * kf * amp, x[5] * kf * amp, x[6], 0)) if False else L.append((x[0], x[1], x[2], x[3] * kf * amp * (1.25 if inside else 1.0), x[4] * kf * amp * (1.25 if inside else 1.0), x[5] * kf * amp * (1.25 if inside else 1.0), x[6], 0))
        for (lx, ly, lz, r_, g_, b_, rad) in info['lights']: L.append((lx, ly, lz, r_, g_, b_, rad, 0))
        cs = np.array(c['p']); cs3 = np.array([cs[0], c['gy'](*cs), cs[1]]); toc = n3(np.array([cp[0] - cs3[0], 0, cp[2] - cs3[2]])); rightc = np.array([toc[2], 0, -toc[0]]); ik = 0.5 if inside else 0.36
        L.append(tuple(cs3 + toc * 2.2 + rightc * -1.6 + [0, 2.4, 0]) + (1.9 * ik, 1.5 * ik, 1.2 * ik, 9.0, 0)); L.append(tuple(cs3 - toc * 1.8 + rightc * 1.8 + [0, 2.2, 0]) + (0.9 * (0.5 + dusk * 0.5) * 1.3, 1.2 * 1.1, 1.9 * 1.2, 9.0, 0))
        wt = info['wand']; magic = 0.0
        for a, b2, pw in CASTS:
            if a <= t < b2: magic = pw * np.sin(np.pi * (t - a) / (b2 - a)) ** 0.5
        if wt is not None:
            L.append((*wt, (0.9 + 1.4 * magic) * 1.2, (0.6 + 0.6 * magic), (1.6 + 1.4 * magic) * 1.1, 8.0 + 4 * magic, 0))
        e.update(P_CLOUDCOV=0.90)
        if os.environ.get('NOSHADOW'): e.update(P_SH0R=0.0, P_SH1R=0.0)
        sp = s.sprites(t, cp, f, info, wt, magic, dusk, c)
        return frame_bytes(e, np.array([l_[:8] for l_ in L], float).reshape(-1, 8), pal, vis, sp, NB)
    def sprites(s, t, cp, f, info, wt, magic, dusk, c):
        out = []; rng = np.random.default_rng(int(t * 24))
        def add(p, size, col, a, typ, rot=0.0, st=1.0): out.append((p[0], p[1], p[2], size, col[0], col[1], col[2], a, typ, rot, st, 0))
        for fl in [*FLAMES[np.linalg.norm(FLAMES - cp, axis=1) < 26]] + info['flames']:
            add(fl + [0, 0.0, 0], 0.075, (1.0, 0.55, 0.15), 1.0, 3, rng.uniform(0, 6)); add(fl, 0.35, (1.0, 0.5, 0.15), 0.35, 0)
        for lp in LAMPS[np.linalg.norm(LAMPS - cp, axis=1) < 170]: add(lp, 0.95, (1.0, 0.62, 0.28), 0.55 + 0.5 * dusk, 0)
        fz = np.array([0.0, Y0 + 8.7, 92.0])
        if np.linalg.norm(fz - cp) < 70:
            for i in range(46):
                ph = (t * 0.8 + i / 46.0) % 1.0; th = i * 2.399; v = 2.6 + 0.6 * np.sin(i); q = ph * 1.5; add(fz + [np.cos(th) * v * q, 3.4 * q - 4.9 * q * q, np.sin(th) * v * q], 0.05, (0.8, 0.92, 1.0), 0.5, 0)
        pc = np.array([c['p'][0], c['gy'](*c['p']), c['p'][1]])
        if 66 <= t < 93 or 92 <= t < 100:
            for i in range(55):
                ph = (t * 0.11 + i * 0.0731) % 1.0; q = np.array([pc[0] + (i * 7.3 % 9) - 4.5 + 2 * np.sin(t * 0.6 + i), pc[1] + 6.0 - 6.4 * ph, pc[2] + (i * 3.7 % 7) - 3.5 + 1.5 * np.cos(t * 0.5 + i)]); add(q, 0.045, (0.85, 0.12, 0.2), 0.9, 2, t * 2 + i, 1.0)
        if dusk > 0.2 or 104 <= t < 160:
            for i in range(50):
                q = pc + [np.sin(t * 0.3 + i * 1.7) * (2 + i % 5), 0.6 + (i * 0.37) % 3.0 + 0.3 * np.sin(t * 0.8 + i), np.cos(t * 0.27 + i * 2.1) * (2 + i % 4)]; add(q, 0.025, (1.0, 0.85, 0.45), 0.9, 0)
        if t >= 171.6:
            for i in range(26): ph = (t * 0.35 + i / 26) % 1; q = pc + [np.sin(i * 4.1) * 1.6, 0.3 + ph * 4.0, np.cos(i * 2.3) * 1.6]; add(q, 0.05 * (1 - ph) + 0.01, (1.0, 0.78, 0.45), 0.9 * (1 - ph), 1)
        if wt is not None:
            s.tips.append((t, wt.copy())); s.tips = [x for x in s.tips if t - x[0] < 1.3]
            add(wt, 0.16 + 0.25 * magic, (0.8, 0.9, 1.6), 0.9 + magic, 0); add(wt, 0.22 + 0.35 * magic, (1.0, 0.8, 1.0), 0.7 * (0.3 + magic), 1, t * 2)
            if magic > 0.05:
                for k, (tt_, pos) in enumerate(reversed(s.tips)):
                    age = t - tt_; fa = max(0.0, 1 - age / 1.2); add(pos + [0.02 * np.sin(k + t * 9), 0.02 * np.cos(k * 1.3 + t * 7), 0], (0.05 + 0.08 * magic) * fa, (0.55 + 0.45 * np.sin(k * 0.3), 0.5, 1.5), 0.9 * magic * fa, 0)
                for i in range(40 + int(60 * magic)):
                    ph = (t * 0.9 + i * 0.0377) % 1; th = i * 2.399; rr = ph * (0.8 + 1.4 * magic); add(wt + [np.cos(th) * rr, 0.25 * ph + 0.3 * np.sin(th * 3) * ph, np.sin(th) * rr], 0.035 * (1 - ph) + 0.008, (1.4, 0.9 + 0.5 * np.sin(i), 1.6), 0.9 * (1 - ph), 1, i)
                add(wt - f * 0.2, 0.55 + 0.9 * magic, (0.9, 0.7, 1.7), 0.8 * magic, 6, t * 0.7)
        if 169.4 <= t < 171.7:
            k = sm((t - 169.4) / 1.0)
            for i in range(26): add(pc + [0, i * 0.5 * k, 0], 0.7 + 0.3 * np.sin(i), (1.6, 1.3, 1.8), 0.8 * (1 - 0.02 * i), 0)
        return np.array(out, float).reshape(-1, 12)

def stream(f0, f1):
    d = Director(); out = sys.stdout.buffer
    for fi in range(max(0, f0 - 60), f1):
        t = fi / FPS; fr = d.frame(t, emit=(fi >= f0))
        if fr is not None: out.write(fr)
    out.flush()

def sheet(W, H, times):
    from PIL import Image
    data = b''
    for t in times:
        d = Director(); fr = None
        for fi in range(int(t * FPS) - 36, int(t * FPS) + 1):
            fr = d.frame(max(fi, 0) / FPS, emit=(fi == int(t * FPS)))
        data += fr
    r = subprocess.run(['/tmp/work/build/render', '/tmp/work/build/world.bin', str(W), str(H), str(int(W * 1.5))], input=data, capture_output=True)
    print(r.stderr.decode()[-600:])
    raw = np.frombuffer(r.stdout, np.uint8).reshape(-1, H, W, 3); n = len(raw); cols = 3
    rows = [np.concatenate(list(raw[i:i + cols]) + [np.zeros((H, W, 3), np.uint8)] * (cols - len(raw[i:i + cols])), 1) for i in range(0, n, cols)]
    Image.fromarray(np.concatenate(rows, 0)).save('/tmp/work/build/dir_sheet.jpg', quality=88); print('sheet', n)

def dry():
    d = Director(); t = 0.0; bad = 0
    while t < 241.0:
        try: d.frame(t, emit=True)
        except Exception as ex:
            import traceback; bad += 1; print('ERR at', t, repr(ex)); traceback.print_exc(limit=3)
            if bad > 3: break
        t += 1 / 6.0
    print('dry done, errors:', bad)

if __name__ == '__main__':
    if sys.argv[1] == 'dry': dry()
    elif sys.argv[1] == 'stream': stream(int(sys.argv[2]), int(sys.argv[3]))
    else: sheet(int(sys.argv[2]), int(sys.argv[3]), [float(x) for x in sys.argv[4:]])
