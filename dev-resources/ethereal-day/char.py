"""Meiko XPS importer -> World objects (skinned)."""
import numpy as np, pickle, os, re
from worldlib import *

MEIKO = '/tmp/work/meiko'
S_CHAR = 0.72

def parse_name(n):
    m = re.match(r'(\d+)_(.*)', n); grp = int(m.group(1)); rest = m.group(2)
    vis = None
    if rest.startswith('+'): vis = True
    elif rest.startswith('-'): vis = False
    return grp, vis, rest

def load_character(W, S=S_CHAR, tex_max=2048):
    bones, meshes = pickle.load(open('/tmp/work/meiko.pkl', 'rb'))
    sk = Skeleton(bones, mirror=True); sk.rest *= S; sk.local_off *= S
    objs = {}
    have = lambda f: os.path.exists(f'{MEIKO}/{f}')
    for mi, m in enumerate(meshes):
        grp, vis, rest = parse_name(m['name'])
        if vis is False or grp in (26, 27): continue
        base = m['tex'][0][0].replace('.png', '')
        V = m['V'].astype(np.float64).copy(); N = m['N'].astype(np.float64).copy()
        V[:, 0] *= -1; N[:, 0] *= -1; V *= S
        T = m['F'].copy()
        # winding vs normals
        fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); an = N[T[:, 0]] + N[T[:, 1]] + N[T[:, 2]]
        if (fn * an).sum() < 0: T = T[:, [0, 2, 1]]
        UV = m['UV'].copy()
        names = [t[0] for t in m['tex']]
        d = names[0]; stem = d.replace('_diffuse.png', '')
        tex = lambda fn_: W.tex_file(f'{MEIKO}/{fn_}', tex_max) if (fn_ and have(fn_)) else -1
        t0 = tex(d)
        lm = [n for n in names if 'lightmap' in n]; t1 = tex(lm[0]) if lm else -1
        nm = f'{stem}_normal.png'; t2 = tex(nm) if have(nm) else -1
        sp = None
        for cand in (f'{stem}_specular.png', f'{stem}_reflection.png'):
            if have(cand): sp = cand; break
        t3 = tex(sp) if sp else -1
        key = rest.split('_')[0].lower()
        kw = dict(t0=t0, t1=t1, t2=t2, t3=t3, wrap=0.35, spec=0.35, gloss=30, nms=0.0, t1mode=0, toon=0.35, flags=0)
        if 'body' in stem or 'face' in stem or 'mouth' in stem:
            kw.update(sss=0.9, spec=0.12, gloss=22, wrap=0.5, toon=0.25, rim=0.25, t1mode=1)
        if 'face' in stem: kw.update(t1mode=1)
        if 'hair' in stem:
            hs = [f'{stem}_specular1.png']; kw.update(spec=0.9, gloss=60, wrap=0.4, rim=0.9, t3=tex(hs[0]) if have(hs[0]) else -1, toon=0.2)
        if 'eye' in stem or 'eyedetail' in stem: kw.update(spec=0.0, wrap=0.6, toon=0.0, rim=0.0)
        if grp in (25, 21): kw['flags'] = F_ATEST; kw['aref'] = 0.45
        if 'feathers' in stem or 'frills' in stem: kw['flags'] = F_ATEST; kw['aref'] = 0.4; kw.update(wrap=0.55, spec=0.2, rim=0.5)
        if t2 >= 0: kw['nms'] = 0.8
        if any(x in stem for x in ('boots', 'belts', 'cuffs', 'gloves', 'shirt', 'metal', 'belt2', 'skirt1', 'skirt2')): kw.update(spec=0.55, gloss=48, refl=0.20 if t3 >= 0 else 0.0, rim=0.45)
        if 'stockings' in stem: kw.update(spec=0.15, wrap=0.5)
        if 'lashes' in stem or 'eyebrows' in stem or 'folds' in stem: kw.update(spec=0, toon=0, rim=0)
        if m['name'].find('in')>=0 and re.search(r'(in|in!|in1nPart!)_', rest + '_') and ('skirt' in stem or 'shirt' in stem or 'boots' in stem or 'cuffs' in stem or 'belts' in stem): pass
        if grp in (24,) and ('skirt' in rest or 'feathers' in rest or 'frills' in rest): kw['flags'] |= F_DOUBLE
        if 'in' in rest.split('_')[0][-3:] and False: pass
        mid = W.mat(**kw)
        bi = np.clip(m['BI'], 0, len(bones) - 1).astype(np.uint16); bw = m['BW'].astype(np.float32)
        s = bw.sum(1, keepdims=True); s[s == 0] = 1; bw = bw / s
        W.add(V, N, UV, T, mid, col=np.ones((len(V), 4)), skin=(bi, bw), name=rest)
        objs[rest] = len(W.objs) - 1
    return sk, objs
