"""MBSE Ethereal Day — world builder library: meshes, materials, textures, binary writers, skeleton FK."""
import numpy as np, struct, os
from PIL import Image

F_ATEST, F_BLEND, F_DOUBLE, F_NOCAST, F_NORECV, F_ADD, F_UNLIT = 1, 2, 4, 8, 16, 32, 64
M = dict(t0=0, t1=1, t2=2, t3=3, br=4, bg=5, bb=6, ba=7, er=8, eg=9, eb=10, spec=11, gloss=12, rim=13, refl=14, flags=15,
         wrap=16, emtex=17, aref=18, sss=19, fog=20, nms=21, t1mode=22, toon=23, su=24, sv=25, det=26, deta=27)

class World:
    def __init__(s):
        s.tex = []; s.texnames = {}; s.mats = []; s.objs = []; s.sky_tex = -1
    # ---- textures
    def tex_arr(s, name, arr):
        if name in s.texnames: return s.texnames[name]
        a = np.ascontiguousarray(arr.astype(np.uint8))
        if a.ndim == 2: a = np.stack([a] * 3 + [np.full_like(a, 255)], -1)
        if a.shape[2] == 3: a = np.concatenate([a, np.full(a.shape[:2] + (1,), 255, np.uint8)], 2)
        s.tex.append(a); s.texnames[name] = len(s.tex) - 1; return s.texnames[name]
    def tex_file(s, path, maxsize=2048, name=None):
        name = name or path
        if name in s.texnames: return s.texnames[name]
        im = Image.open(path).convert('RGBA')
        if max(im.size) > maxsize:
            k = maxsize / max(im.size); im = im.resize((max(1, int(im.width * k)), max(1, int(im.height * k))), Image.LANCZOS)
        return s.tex_arr(name, np.array(im))
    # ---- materials
    def mat(s, **kw):
        m = np.zeros(32, np.float32); m[M['t0']] = m[M['t1']] = m[M['t2']] = m[M['t3']] = -1
        m[M['br']] = m[M['bg']] = m[M['bb']] = 1; m[M['ba']] = 1; m[M['gloss']] = 24; m[M['fog']] = 1; m[M['aref']] = 0.5; m[M['nms']] = 0
        base = kw.pop('base', None); emis = kw.pop('emis', None)
        if base is not None: m[4:7] = base[:3]
        if emis is not None: m[8:11] = emis[:3]
        for k, v in kw.items(): m[M[k]] = v
        s.mats.append(m); return len(s.mats) - 1
    # ---- geometry: V (n,3) world pos, N (n,3), UV (n,2), T (m,3) ints, mat int or (m,), col (n,4) 0..1
    def add(s, V, N, UV, T, mat, col=None, skin=None, name=''):
        V = np.asarray(V, np.float32); n = len(V)
        if col is None: col = np.ones((n, 4), np.float32)
        col = np.asarray(col, np.float32)
        if col.shape[1] == 3: col = np.concatenate([col, np.ones((n, 1), np.float32)], 1)
        T = np.asarray(T, np.int32)
        mt = np.full(len(T), mat, np.int32) if np.isscalar(mat) else np.asarray(mat, np.int32)
        o = dict(V=V, N=np.asarray(N, np.float32), UV=np.asarray(UV, np.float32), T=T, mat=mt, col=col, skin=skin, name=name)
        s.objs.append(o); return o
    def write(s, outdir, nbones):
        os.makedirs(outdir, exist_ok=True)
        # texture pack
        with open(f'{outdir}/tex.bin', 'wb') as f:
            f.write(struct.pack('<i', len(s.tex)))
            for a in s.tex: f.write(struct.pack('<ii', a.shape[1], a.shape[0])); f.write(a.tobytes())
        static = [o for o in s.objs if o['skin'] is None]; skinned = [o for o in s.objs if o['skin'] is not None]
        order = static + skinned
        vcount = 0; tcount = 0; vparts = []; tparts = []; oparts = []; skin_v0 = sum(len(o['V']) for o in static)
        for o in order:
            n = len(o['V']); V = o['V']
            bi = np.zeros((n, 4), np.uint16); bw = np.zeros((n, 4), np.float32); bw[:, 0] = 1
            flags = 0
            if o['skin'] is not None:
                bi, bw = o['skin']; flags |= 1
            if n:
                c = (V.min(0) + V.max(0)) / 2; r = float(np.linalg.norm(V - c, axis=1).max())
            else: c = np.zeros(3); r = 0
            vert = np.zeros(n, dtype=[('p', '<f4', 3), ('n', '<f4', 3), ('uv', '<f4', 2), ('c', 'u1', 4), ('bi', '<u2', 4), ('bw', '<f4', 4)])
            vert['p'] = V; vert['n'] = o['N']; vert['uv'] = o['UV']; vert['c'] = np.clip(o['col'] * 255 + 0.5, 0, 255).astype(np.uint8)
            vert['bi'] = bi; vert['bw'] = bw
            T = o['T'] + vcount
            tri = np.zeros(len(T), dtype=[('a', '<i4'), ('b', '<i4'), ('c', '<i4'), ('m', '<i4')])
            tri['a'], tri['b'], tri['c'], tri['m'] = T[:, 0], T[:, 1], T[:, 2], o['mat']
            ob = struct.pack('<iiii3ffii', tcount, len(T), vcount, n, c[0], c[1], c[2], r, flags, 0)
            vparts.append(vert.tobytes()); tparts.append(tri.tobytes()); oparts.append(ob)
            vcount += n; tcount += len(T)
        with open(f'{outdir}/world.bin', 'wb') as f:
            f.write(struct.pack('<8i', 0x4D425345, vcount, tcount, len(s.mats), len(order), nbones, skin_v0, s.sky_tex))
            f.write(np.array(s.mats, np.float32).tobytes())
            for b in oparts: f.write(b)
            for b in vparts: f.write(b)
            for b in tparts: f.write(b)
        return dict(verts=vcount, tris=tcount, objs=len(order), tex=len(s.tex), mats=len(s.mats))

# ------------------------------------------------------------------ primitives
def _norm(v):
    l = np.linalg.norm(v, axis=-1, keepdims=True); return v / np.maximum(l, 1e-9)

def box(c, size, uvs=1.0, rot_y=0.0, top_uv=None, bottom=True):
    """axis box centered at c with size (sx,sy,sz); UV in metres/uvs; returns V,N,UV,T"""
    sx, sy, sz = [x / 2 for x in size]
    faces = [((1, 0, 0), (0, 0, 1), (0, 1, 0)), ((-1, 0, 0), (0, 0, -1), (0, 1, 0)), ((0, 1, 0), (1, 0, 0), (0, 0, -1)),
             ((0, -1, 0), (1, 0, 0), (0, 0, 1)), ((0, 0, 1), (-1, 0, 0), (0, 1, 0)), ((0, 0, -1), (1, 0, 0), (0, 1, 0))]
    V = []; N = []; UV = []; T = []
    ext = np.array([sx, sy, sz])
    for fi, (n, u, v) in enumerate(faces):
        if fi == 3 and not bottom: continue
        n = np.array(n, float); u = np.array(u, float); v = np.array(v, float)
        k = len(V); su = abs(u) @ ext; sv = abs(v) @ ext
        for (a, b) in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
            V.append(n * ext * 1 + u * a * su + v * b * sv if False else n * (abs(n) @ ext) + u * a * su + v * b * sv)
            N.append(n); UV.append(((a * su + su) / uvs, (b * sv + sv) / uvs))
        T += [(k, k + 1, k + 2), (k, k + 2, k + 3)]
    V = np.array(V); N = np.array(N); UV = np.array(UV); T = np.array(T)
    # orient triangles outward
    for i, t in enumerate(T):
        fn = np.cross(V[t[1]] - V[t[0]], V[t[2]] - V[t[0]])
        if fn @ N[t[0]] < 0: T[i] = t[[0, 2, 1]]
    if rot_y:
        cs, sn = np.cos(rot_y), np.sin(rot_y); R = np.array([[cs, 0, sn], [0, 1, 0], [-sn, 0, cs]]); V = V @ R.T; N = N @ R.T
    return V + np.array(c), N, UV, T

def lathe(profile, segs=32, c=(0, 0, 0), uvs=1.0, smooth=True, ang0=0.0, ang1=2 * np.pi, uvmode='m'):
    """profile: list of (radius, y); builds surface of revolution around Y, outward-facing"""
    P = np.array(profile, float); m = len(P); V = []; N = []; UV = []; T = []
    # profile tangent normals
    d = np.gradient(P, axis=0); nr = d[:, 1]; ny = -d[:, 0]  # outward normal for profile going upward => (dy, -dr)
    nn = _norm(np.stack([nr, ny], 1))
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    for j in range(segs + 1):
        a = ang0 + (ang1 - ang0) * j / segs; ca, sa = np.cos(a), np.sin(a)
        for i in range(m):
            V.append((P[i, 0] * ca, P[i, 1], P[i, 0] * sa)); N.append((nn[i, 0] * ca, nn[i, 1], nn[i, 0] * sa))
            UV.append((j / segs * (P[:, 0].max() * (ang1 - ang0)) / uvs, arc[i] / uvs))
    for j in range(segs):
        for i in range(m - 1):
            a = j * m + i; b = (j + 1) * m + i
            T += [(a, b, a + 1), (b, b + 1, a + 1)]
    V = np.array(V) + np.array(c); N = np.array(N); UV = np.array(UV); T = np.array(T)
    for i, t in enumerate(T):
        fn = np.cross(V[t[1]] - V[t[0]], V[t[2]] - V[t[0]])
        if fn @ N[t[0]] < 0: T[i] = t[[0, 2, 1]]
    return V, N, UV, T

def merge(parts):
    V = []; N = []; UV = []; T = []; k = 0
    for p in parts:
        V.append(p[0]); N.append(p[1]); UV.append(p[2]); T.append(p[3] + k); k += len(p[0])
    return np.concatenate(V), np.concatenate(N), np.concatenate(UV), np.concatenate(T)

def xform(p, R=None, t=(0, 0, 0), s=1.0):
    V, N, UV, T = p
    if R is not None: V = V @ R.T; N = N @ R.T
    return V * s + np.array(t), N, UV, T

def rot_y(a):
    c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
def rot_x(a):
    c, s = np.cos(a), np.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
def rot_z(a):
    c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

def grid(c, sx, sz, nx, nz, uvs=1.0, y=0.0):
    xs = np.linspace(-sx / 2, sx / 2, nx + 1); zs = np.linspace(-sz / 2, sz / 2, nz + 1)
    X, Z = np.meshgrid(xs, zs); V = np.stack([X + c[0], np.full_like(X, c[1]) + y, Z + c[2]], -1).reshape(-1, 3)
    UV = np.stack([(X + sx / 2) / uvs, (Z + sz / 2) / uvs], -1).reshape(-1, 2); N = np.tile([0, 1, 0], (len(V), 1)).astype(float)
    T = []
    for j in range(nz):
        for i in range(nx):
            a = j * (nx + 1) + i; T += [(a, a + nx + 1, a + 1), (a + 1, a + nx + 1, a + nx + 2)]
    T = np.array(T)
    for i, t in enumerate(T):
        fn = np.cross(V[t[1]] - V[t[0]], V[t[2]] - V[t[0]])
        if fn[1] < 0: T[i] = t[[0, 2, 1]]
    return V, N, UV, T

# ------------------------------------------------------------------ skeleton
class Skeleton:
    def __init__(s, bones, mirror=True):
        s.names = [b[0] for b in bones]; s.parent = np.array([b[1] for b in bones]); P = np.array([b[2] for b in bones], float)
        if mirror: P[:, 0] *= -1
        s.rest = P; s.n = len(bones); s.idx = {n: i for i, n in enumerate(s.names)}
        s.local_off = P - np.where(s.parent[:, None] >= 0, P[np.maximum(s.parent, 0)], 0)
        s.children = [[] for _ in range(s.n)]
        for i, p in enumerate(s.parent):
            if p >= 0: s.children[p].append(i)
    def fk(s, Rl, root_t=None):
        """Rl: (n,3,3) local rotations (about rest-frame axes). returns world R (n,3,3) and joint positions (n,3)"""
        Rw = np.zeros((s.n, 3, 3)); Pw = np.zeros((s.n, 3))
        for i in range(s.n):
            p = s.parent[i]
            if p < 0: Rw[i] = Rl[i]; Pw[i] = s.rest[i] + (root_t if root_t is not None else 0)
            else: Rw[i] = Rw[p] @ Rl[i]; Pw[i] = Pw[p] + Rw[p] @ s.local_off[i]
        return Rw, Pw
    def skin(s, Rw, Pw):
        """3x4 skin matrices (n,12): x' = Rw (x - rest) + Pw"""
        M = np.zeros((s.n, 3, 4)); M[:, :, :3] = Rw; M[:, :, 3] = Pw - np.einsum('nij,nj->ni', Rw, s.rest); return M.reshape(s.n, 12).astype(np.float32)

def write_frames(path, idxpath, frames):
    """frames: iterable of (hdr[64] float32, bones (K,12) float32, sprites (n,12) float32)"""
    offs = []; pos = 0
    with open(path, 'wb') as f:
        for h, b, sp in frames:
            offs.append(pos); h = np.asarray(h, np.float32).copy(); h[41] = len(sp)
            d = h.tobytes() + np.asarray(b, np.float32).tobytes() + np.asarray(sp, np.float32).reshape(-1).tobytes()
            f.write(d); pos += len(d)
    np.array(offs, np.uint64).tofile(idxpath)
