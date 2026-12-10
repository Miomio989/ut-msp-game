"""Meiko (XPS) importer -> skinned dynamic mesh + skeleton for the Vibrant Mood renderer."""
import numpy as np, pickle, os, re
from PIL import Image
from core import *

MEIKO_DIR = os.environ.get('MEIKO_DIR', '/tmp/work/in/meiko')
PKL = os.environ.get('MEIKO_PKL', '/tmp/work/meiko.pkl')

def _load(fn, cap, alpha=True):
    im = Image.open(os.path.join(MEIKO_DIR, fn)).convert('RGBA'); w, h = im.size
    pw = min(cap, 1 << int(np.round(np.log2(max(w, 4))))); ph = min(cap, 1 << int(np.round(np.log2(max(h, 4)))))
    if (pw, ph) != (w, h): im = im.resize((pw, ph), Image.LANCZOS)
    return np.asarray(im).copy()

def parse_name(n):
    m = re.match(r'(\d+)_(.*)', n); grp = int(m.group(1)); rest = m.group(2)
    return grp, (True if rest.startswith('+') else False if rest.startswith('-') else None), rest

def build_character(sc, height=1.62, rim=0.55):
    bones, meshes = pickle.load(open(PKL, 'rb'))
    import re as _re
    swap = lambda n: _re.sub(r'\b(left|right)\b', lambda m: 'right' if m.group(1) == 'left' else 'left', n)
    names = [swap(b[0]) for b in bones]; parent = np.array([b[1] for b in bones]); rest = np.array([b[2] for b in bones], float); rest[:, 2] *= -1
    # height from visible body mesh
    body = [m for m in meshes if 'body' in m['name']][0]; ymax = max(m['V'][:, 1].max() for m in meshes if 'hair' in m['name'] or 'crown' in m['name'] or 'face' in m['name'])
    S = height / ymax; rest *= S
    bone_base = sc.alloc_bones(len(bones)); assert bone_base == 0
    me = Mesh(); have = lambda f: os.path.exists(os.path.join(MEIKO_DIR, f)); used = []
    for mi, m in enumerate(meshes):
        grp, vis, rest_name = parse_name(m['name'])
        if vis is False or grp in (26, 27): continue
        d = m['tex'][0][0]; stem = d.replace('_diffuse.png', '')
        if any(k and k in stem for k in os.environ.get('SKIP', 'eyedetail').split(',')): continue   # eyedetail overlay z-fights with the nose bridge (orange speckle artifact) -> iris colour is baked into eye texture instead
        cap = 2048 if any(k in stem for k in ('face', 'body', 'eye', 'hair', 'mouth')) else 1024
        key = 'ch_' + stem
        if key + '_d' not in sc.texmap:
            diff = _load(d, cap)
            if stem.endswith('_eye') or stem == 'meiko_eye':
                import colorsys
                hsv = np.asarray(Image.fromarray(diff).convert('RGB').convert('HSV')).astype(np.float32); h_, s_, v_ = hsv[..., 0] / 255., hsv[..., 1] / 255., hsv[..., 2] / 255.
                m_ = (h_ > 0.48) & (h_ < 0.75) & (s_ > 0.22)             # blue iris -> warm amber (original character colour), brighter limbal glow
                h_ = np.where(m_, 0.075 + (h_ - 0.6) * 0.15, h_); s_ = np.where(m_, np.clip(s_ * 1.15 + 0.1, 0, 1), s_); v_ = np.where(m_, np.clip(v_ * 1.25 + 0.06, 0, 1), v_)
                rgb = np.asarray(Image.fromarray((np.stack([h_, s_, v_], -1) * 255).astype(np.uint8), 'HSV').convert('RGB')); diff = np.concatenate([rgb, diff[..., 3:4]], -1)
            sc.texture(key + '_d', diff)
        diff = sc.tex[sc.texmap[key + '_d']]
        has_alpha = (diff[..., 3] < 250).mean() > 0.002
        nfile = f'{stem}_normal.png'; sfile = next((f'{stem}_{k}.png' for k in ('specular', 'reflection') if have(f'{stem}_{k}.png')), None)
        tn = None
        if have(nfile) or sfile:
            if key + '_n' not in sc.texmap:
                ncap = 1024 if have(nfile) else 256; pack = np.zeros((ncap, ncap, 4), np.uint8); pack[..., :2] = 128; pack[..., 2] = 255; pack[..., 3] = 255
                if have(nfile):
                    nm = _load(nfile, ncap); nm = np.asarray(Image.fromarray(nm).resize((ncap, ncap), Image.LANCZOS)); pack[..., :2] = nm[..., :2]
                if sfile:
                    sp = Image.open(os.path.join(MEIKO_DIR, sfile)).convert('L').resize((ncap, ncap), Image.LANCZOS); pack[..., 3] = np.asarray(sp)
                sc.texture(key + '_n', pack)
            tn = key + '_n'
        kw = dict(spec=0.25, gloss=30, rim=rim * 0.6, tint=(1, 1, 1), nstr=0.8 if tn and have(nfile) else 0.0)
        fl = F_ATEST if has_alpha else 0
        if os.environ.get('FACE_NOATEST') and stem.endswith('face'): fl = 0
        if any(k in stem for k in ('body', 'face', 'mouth')): kw.update(spec=0.16, gloss=24, rim=rim * 0.9, sss=0.65); fl |= F_SKIN
        if 'hair' in stem: kw.update(spec=0.85, gloss=70, rim=rim * 1.6)
        if 'eye' in stem: kw.update(spec=0.5, gloss=90, rim=0.0)
        if any(k in stem for k in ('boots', 'belts', 'cuffs', 'gloves', 'shirt', 'metal', 'belt2')): kw.update(spec=0.7, gloss=50, refl=0.22, rim=rim)
        if any(k in stem for k in ('skirt', 'frills', 'feathers')): kw.update(spec=0.18, gloss=20, rim=rim * 1.2)
        if 'stockings' in stem: kw.update(spec=0.2, rim=rim * 0.7)
        if any(k in stem for k in ('lashes', 'eyebrows', 'folds')): kw.update(spec=0.0, rim=0.0)
        mat = sc.material(f'ch_{stem}_{fl}', diffuse=key + '_d', normal=tn, flags=fl, aref=0.45, **kw)
        V = m['V'].astype(np.float64).copy(); N = m['N'].astype(np.float64).copy(); V[:, 2] *= -1; N[:, 2] *= -1; V *= S
        F_ = m['F']; EF = os.environ.get('EYEFIX', '0')
        if 'eyedetail' in stem and EF != '0':
            Vo = m['V'].astype(np.float64)   # model space (pre flip); face looks +z
            if EF == '1':
                for sg in (1, -1):
                    s_ = (Vo[:, 0] * sg) > 0; cen = Vo[s_].mean(0); Vo[s_, 0] = cen[0] + (Vo[s_, 0] - cen[0]) * 0.86; Vo[s_, 1] = cen[1] + (Vo[s_, 1] - cen[1]) * 0.86
            if EF == '2': F_ = m['F'][(np.abs(Vo[m['F'], 0]) > 0.034).all(1)]
            if EF == '3': Vo[:, 2] -= 0.0016
            V = Vo.copy(); V[:, 2] *= -1; V *= S
        BI = np.clip(m['BI'], 0, len(bones) - 1).astype(np.uint16); BW = m['BW'].astype(np.float32); s_ = BW.sum(1, keepdims=True); s_[s_ == 0] = 1; BW = BW / s_
        me.add(V, m['UV'], F_, mat, N=N, BI=BI, BW=BW); used.append(rest_name)
    me.skinned = True
    obj = sc.add_dynamic('meiko', me)
    print('character: S=%.3f, %d parts, %d verts' % (S, len(used), me.nv))
    return dict(names=names, parent=parent, rest=rest, obj=obj, S=S, nb=len(bones), idx={n: i for i, n in enumerate(names)})
