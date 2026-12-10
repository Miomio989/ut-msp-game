"""Vibrant Mood - core data layer: mesh builder, primitives, chunking, world.bin packer, frame record writer."""
import numpy as np, re, os, struct

HERE = os.path.dirname(os.path.abspath(__file__))
PRM = {}
for _l in open(os.path.join(HERE, '..', 'render', 'params.h')):
    _m = re.match(r'#define (P_\w+) (\d+)', _l)
    if _m: PRM[_m.group(1)] = int(_m.group(2))
MT = {}
for _l in open(os.path.join(HERE, '..', 'render', 'params.h')):
    _m = re.match(r'#define ((?:MT|F)_\w+) (\d+)', _l)
    if _m: MT[_m.group(1)] = int(_m.group(2))
F_ATEST, F_UNLIT, F_WATER, F_FOLIAGE, F_ADD, F_SKIN, F_HAIR, F_EMISDIF, F_NOSHADOW = 1, 2, 4, 8, 16, 32, 64, 128, 256

VTX = np.dtype([('p', '<f4', 3), ('n', '<f4', 3), ('t', '<f4', 3), ('uv', '<f4', 2), ('c', 'u1', 4), ('ao', 'u1'), ('hand', 'u1'), ('pad', 'u1', 2)])
DVTX = np.dtype([('v', VTX), ('bi', '<u2', 4), ('bw', '<f4', 4)])
assert VTX.itemsize == 52 and DVTX.itemsize == 76

def nrm(a, eps=1e-12):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), eps)

def vertex_normals(P, F):
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    N = np.zeros_like(P)
    for k in range(3): np.add.at(N, F[:, k], fn)
    return nrm(N)

def tangents(P, N, UV, F):
    p0, p1, p2 = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]; u0, u1, u2 = UV[F[:, 0]], UV[F[:, 1]], UV[F[:, 2]]
    e1, e2 = p1 - p0, p2 - p0; d1, d2 = u1 - u0, u2 - u0
    r = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]; r = np.where(np.abs(r) < 1e-14, 1e-14, r)
    Tf = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / r[:, None]; Bf = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) / r[:, None]
    T = np.zeros_like(P); B = np.zeros_like(P)
    for k in range(3): np.add.at(T, F[:, k], Tf); np.add.at(B, F[:, k], Bf)
    T = T - N * (T * N).sum(1, keepdims=True); bad = np.linalg.norm(T, axis=1) < 1e-9
    alt = np.cross(N, np.array([0, 1.0, 0])); alt2 = np.cross(N, np.array([1.0, 0, 0]))
    alt = np.where((np.linalg.norm(alt, axis=1) < 1e-6)[:, None], alt2, alt)
    T = np.where(bad[:, None], alt, T); T = nrm(T)
    hand = ((np.cross(N, T) * B).sum(1) < 0)
    return T, hand

class Mesh:
    def __init__(s):
        s.P, s.N, s.UV, s.F, s.M, s.C, s.AO, s.BI, s.BW = [], [], [], [], [], [], [], [], []; s.nv = 0; s.stack = [np.eye(4)]; s.skinned = False
    def push(s, M): s.stack.append(s.stack[-1] @ M)
    def pop(s): s.stack.pop()
    def add(s, P, UV, F, mat, N=None, col=None, ao=1.0, bone=None, BI=None, BW=None):
        P = np.asarray(P, np.float64).reshape(-1, 3); F = np.asarray(F, np.int64).reshape(-1, 3); UV = np.asarray(UV, np.float64).reshape(-1, 2)
        N = vertex_normals(P, F) if N is None else np.asarray(N, np.float64).reshape(-1, 3)
        M = s.stack[-1]
        if not np.allclose(M, np.eye(4)): P = P @ M[:3, :3].T + M[:3, 3]; N = nrm(N @ M[:3, :3].T)
        n = len(P)
        if col is None: col = np.full((n, 3), 255, np.uint8)
        else:
            col = np.asarray(col, np.float64)
            if col.ndim == 1: col = np.tile(col, (n, 1))
            col = np.clip(col * (255 if col.max() <= 1.0 + 1e-9 else 1), 0, 255).astype(np.uint8)
        ao = np.clip(np.broadcast_to(np.asarray(ao, np.float64), (n,)) * 255, 0, 255).astype(np.uint8)
        s.P.append(P); s.N.append(N); s.UV.append(UV); s.F.append(F + s.nv); s.C.append(col); s.AO.append(ao)
        s.M.append(np.broadcast_to(np.asarray(mat, np.int64), (len(F),)).copy())
        if bone is not None: BI = np.zeros((n, 4), np.uint16); BI[:, 0] = bone; BW = np.zeros((n, 4), np.float32); BW[:, 0] = 1; s.skinned = True
        if BI is not None: s.BI.append(np.asarray(BI, np.uint16)); s.BW.append(np.asarray(BW, np.float32))
        s.nv += n
        return s.nv - n
    def cat(s):
        return dict(P=np.concatenate(s.P), N=np.concatenate(s.N), UV=np.concatenate(s.UV), F=np.concatenate(s.F), M=np.concatenate(s.M), C=np.concatenate(s.C), AO=np.concatenate(s.AO),
                    BI=np.concatenate(s.BI) if s.BI else None, BW=np.concatenate(s.BW) if s.BW else None)

def rotx(a): c, s_ = np.cos(a), np.sin(a); return np.array([[1, 0, 0, 0], [0, c, -s_, 0], [0, s_, c, 0], [0, 0, 0, 1.0]])
def roty(a): c, s_ = np.cos(a), np.sin(a); return np.array([[c, 0, s_, 0], [0, 1, 0, 0], [-s_, 0, c, 0], [0, 0, 0, 1.0]])
def rotz(a): c, s_ = np.cos(a), np.sin(a); return np.array([[c, -s_, 0, 0], [s_, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
def trans(x, y, z): M = np.eye(4); M[:3, 3] = [x, y, z]; return M
def scale(x, y=None, z=None): y = x if y is None else y; z = x if z is None else z; return np.diag([x, y, z, 1.0])

# ---------------- primitives (all UVs are metric: metres / tile) ----------------
def quad(m, p0, p1, p2, p3, mat, tile=2.0, col=None, ao=1.0, uv=None, N=None):
    p = np.array([p0, p1, p2, p3], float)
    if uv is None:
        eu = p[1] - p[0]; ev = p[3] - p[0]; lu = np.linalg.norm(eu) + 1e-9; lv = np.linalg.norm(ev) + 1e-9; eu /= lu; ev /= lv
        uv = np.stack([(p - p[0]) @ eu, (p - p[0]) @ ev], 1) / tile
    return m.add(p, uv, [[0, 1, 2], [0, 2, 3]], mat, N=N, col=col, ao=ao)

def box(m, c, s, mat, tile=2.0, col=None, ao=1.0, bottom=True, top=True, sides=(1, 1, 1, 1)):
    """axis-aligned (in local frame) box centred c with size s=(sx,sy,sz). ao: scalar or 6-tuple (+z,-z,+x,-x,top,bottom)."""
    x0, y0, z0 = np.array(c) - np.array(s) / 2; x1, y1, z1 = np.array(c) + np.array(s) / 2
    a = list(ao) if isinstance(ao, (tuple, list)) else [ao] * 6
    A = lambda x, y, z: (x, y, z)
    if sides[0]: quad(m, A(x0, y0, z1), A(x1, y0, z1), A(x1, y1, z1), A(x0, y1, z1), mat, tile, col, a[0])
    if sides[1]: quad(m, A(x1, y0, z0), A(x0, y0, z0), A(x0, y1, z0), A(x1, y1, z0), mat, tile, col, a[1])
    if sides[2]: quad(m, A(x1, y0, z1), A(x1, y0, z0), A(x1, y1, z0), A(x1, y1, z1), mat, tile, col, a[2])
    if sides[3]: quad(m, A(x0, y0, z0), A(x0, y0, z1), A(x0, y1, z1), A(x0, y1, z0), mat, tile, col, a[3])
    if top: quad(m, A(x0, y1, z1), A(x1, y1, z1), A(x1, y1, z0), A(x0, y1, z0), mat, tile, col, a[4])
    if bottom: quad(m, A(x0, y0, z0), A(x1, y0, z0), A(x1, y0, z1), A(x0, y0, z1), mat, tile, col, a[5])

def grid(m, G, mat, tile=2.0, col=None, ao=1.0, smooth=True, closed_u=False, uvscale=(1, 1), flip=False):
    """parametric surface from point grid G[nu,nv,3]. UV from accumulated arc lengths."""
    nu, nv = G.shape[:2]
    du = np.linalg.norm(np.diff(G, axis=0), axis=2); dv = np.linalg.norm(np.diff(G, axis=1), axis=2)
    U = np.concatenate([np.zeros((1, nv)), np.cumsum(du, 0)], 0); Vv = np.concatenate([np.zeros((nu, 1)), np.cumsum(dv, 1)], 1)
    UV = np.stack([U * uvscale[0], Vv * uvscale[1]], -1).reshape(-1, 2) / tile
    ii, jj = np.meshgrid(np.arange(nu - 1), np.arange(nv - 1), indexing='ij'); a = ii * nv + jj; b = (ii + 1) * nv + jj; c = (ii + 1) * nv + jj + 1; d = ii * nv + jj + 1
    F = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
    if flip: F = F[:, ::-1]
    P = G.reshape(-1, 3)
    N = vertex_normals(P, F) if smooth else None
    if col is not None and np.ndim(col) == 3: col = np.asarray(col).reshape(-1, 3)
    if np.ndim(ao) == 2: ao = np.asarray(ao).reshape(-1)
    return m.add(P, UV, F, mat, N=N, col=col, ao=ao)

def lathe(m, prof, mat, c=(0, 0, 0), seg=24, tile=2.0, ao=1.0, col=None, a0=0.0, a1=2 * np.pi, flip=False, uvscale=(1, 1)):
    """prof: list of (radius, y). Surface of revolution around Y at c."""
    prof = np.asarray(prof, float); ang = np.linspace(a0, a1, seg + 1)
    G = np.zeros((seg + 1, len(prof), 3)); G[:, :, 0] = np.cos(ang)[:, None] * prof[None, :, 0] + c[0]; G[:, :, 2] = np.sin(ang)[:, None] * prof[None, :, 0] + c[2]; G[:, :, 1] = prof[None, :, 1] + c[1]
    return grid(m, G, mat, tile, col, ao, True, flip=flip, uvscale=uvscale)

def tube(m, path, radii, mat, seg=8, tile=2.0, col=None, ao=1.0, cap=False):
    path = np.asarray(path, float); n = len(path); radii = np.broadcast_to(np.asarray(radii, float), (n,))
    tg = np.gradient(path, axis=0); tg = nrm(tg); up = np.tile([0, 1.0, 0], (n, 1)); up[np.abs(tg[:, 1]) > 0.92] = [1.0, 0, 0]
    sd = nrm(np.cross(tg, up)); ud = np.cross(sd, tg); ang = np.linspace(0, 2 * np.pi, seg + 1)
    G = path[:, None, :] + radii[:, None, None] * (np.cos(ang)[None, :, None] * sd[:, None, :] + np.sin(ang)[None, :, None] * ud[:, None, :])
    return grid(m, G, mat, tile, col, ao, True)

def extrude_convex(m, poly, z0, z1, mat, tile=2.0, col=None, ao=1.0, caps=True):
    """convex polygon in XY plane (CCW), extruded along Z."""
    poly = np.asarray(poly, float); n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        quad(m, (a[0], a[1], z1), (b[0], b[1], z1), (b[0], b[1], z0), (a[0], a[1], z0), mat, tile, col, ao)
    if caps:
        for z, flip in ((z1, False), (z0, True)):
            P = np.array([[p[0], p[1], z] for p in poly]); F = np.array([[0, i, i + 1] for i in range(1, n - 1)])
            if flip: F = F[:, ::-1]
            uv = P[:, :2] / tile; m.add(P, uv, F, mat, N=np.tile([0, 0, 1.0 if not flip else -1.0], (n, 1)), col=col, ao=ao)

def arch_poly(w, h, rise=None, n=10):
    """pointed (gothic) arch polygon centred at x=0, base y=0. h = total height, rise = pointed part height."""
    rise = w * 0.9 if rise is None else rise; hw = w / 2; r = (hw * hw + rise * rise) / (2 * hw)
    t = np.linspace(0, 1, n); cy = h - rise
    left = [(-hw, 0), (-hw, cy)]; arc_l = [(-hw + r - r * np.cos(a), cy + r * np.sin(a)) for a in np.linspace(0, np.arcsin(rise / r), n)[1:]]
    arc_r = [(-x, y) for x, y in arc_l[::-1][1:]]
    pts = [(-hw, 0), (hw, 0), (hw, cy)] + [(-x, y) for x, y in arc_l[:-1]][::-1][::-1] + [(0, h)]
    # build CCW: base-left, base-right, right side up, right arc to apex, left arc down
    right_arc = [(hw - r + r * np.cos(a), cy + r * np.sin(a)) for a in np.linspace(0, np.arcsin(rise / r), n)]
    left_arc = [(-x, y) for x, y in right_arc[::-1]]
    return np.array([(-hw, 0), (hw, 0)] + right_arc + left_arc[1:] + [(-hw, cy)])

def disc(m, c, r, mat, seg=24, tile=2.0, up=True, ao=1.0, col=None):
    a = np.linspace(0, 2 * np.pi, seg, endpoint=False); P = np.vstack([[c], np.stack([c[0] + r * np.cos(a), np.full(seg, c[1]), c[2] + r * np.sin(a)], 1)])
    F = np.array([[0, 1 + (i + 1) % seg, 1 + i] if up else [0, 1 + i, 1 + (i + 1) % seg] for i in range(seg)])
    m.add(P, (P[:, [0, 2]]) / tile, F, mat, N=np.tile([0, 1.0 if up else -1.0, 0], (len(P), 1)), ao=ao, col=col)

# ---------------- scene container / packer ----------------
class Scene:
    def __init__(s):
        s.tex = []; s.texmap = {}; s.mats = []; s.matmap = {}; s.static = Mesh(); s.dyn = []; s.nbones = 0
    def texture(s, name, arr):
        if name in s.texmap: return s.texmap[name]
        a = np.ascontiguousarray(arr, np.uint8); assert a.ndim == 3 and a.shape[2] == 4 and (a.shape[0] & (a.shape[0] - 1)) == 0 and (a.shape[1] & (a.shape[1] - 1)) == 0, (name, a.shape)
        s.tex.append(a); s.texmap[name] = len(s.tex) - 1; return s.texmap[name]
    def material(s, name, diffuse=None, normal=None, tint=(1, 1, 1), emis=(0, 0, 0), spec=0.1, gloss=20, refl=0.0, rim=0.0, sss=0.0, aref=0.5, nstr=1.0, trans=0.0, flags=0, alpha=1.0):
        if name in s.matmap: return s.matmap[name]
        m = np.zeros(32, np.float32); m[0] = -1 if diffuse is None else s.texture(name + '_d', diffuse) if isinstance(diffuse, np.ndarray) else s.texmap[diffuse]
        m[1] = -1 if normal is None else s.texture(name + '_n', normal) if isinstance(normal, np.ndarray) else s.texmap[normal]
        m[2:5] = tint; m[5:8] = emis; m[8] = spec; m[9] = gloss; m[10] = refl; m[11] = rim; m[12] = sss; m[13] = aref; m[14] = nstr; m[15] = trans; m[16] = flags; m[17] = alpha
        s.mats.append(m); s.matmap[name] = len(s.mats) - 1; return s.matmap[name]
    def alloc_bones(s, n):
        b = s.nbones; s.nbones += n; return b
    def add_dynamic(s, name, mesh):
        s.dyn.append((name, mesh)); return len(s.dyn) - 1
    def pack(s, path, cell=36.0):
        S = s.static.cat(); P, N, UV, F, M, C, AO = S['P'], S['N'], S['UV'], S['F'], S['M'], S['C'], S['AO']
        T, hand = tangents(P, N, UV, F)
        # chunking
        cen = (P[F[:, 0]] + P[F[:, 1]] + P[F[:, 2]]) / 3; key = np.stack([np.floor(cen[:, 0] / cell), np.floor(cen[:, 1] / 40.0), np.floor(cen[:, 2] / cell)], 1).astype(np.int64)
        _, inv = np.unique(key, axis=0, return_inverse=True); inv = inv.reshape(-1); order = np.argsort(inv, kind='stable'); F, M, inv = F[order], M[order], inv[order]
        bounds = np.flatnonzero(np.diff(inv)) + 1; starts = np.r_[0, bounds]; ends = np.r_[bounds, len(F)]
        verts, tris, chunks = [], [], []; vbase = 0; tbase = 0
        vtx = np.zeros(len(P), VTX); vtx['p'] = P; vtx['n'] = N; vtx['t'] = T; vtx['uv'] = UV; vtx['c'][:, :3] = C; vtx['c'][:, 3] = 255; vtx['ao'] = AO; vtx['hand'] = np.where(hand, 255, 0)
        for a, b in zip(starts, ends):
            Fc = F[a:b]; uv_ids, loc = np.unique(Fc, return_inverse=True); loc = loc.reshape(-1, 3); vv = vtx[uv_ids]; pp = vv['p']
            verts.append(vv); t = np.zeros((len(Fc), 4), np.uint32); t[:, :3] = loc + vbase; t[:, 3] = M[a:b]; tris.append(t)
            chunks.append(np.array([*pp.min(0), *pp.max(0)], np.float32).tobytes() + struct.pack('<4I', tbase, len(Fc), vbase, len(uv_ids))); vbase += len(uv_ids); tbase += len(Fc)
        verts = np.concatenate(verts); tris = np.concatenate(tris)
        # dynamic
        dv, dt, ob = [], [], []; dvb = 0; dtb = 0
        for name, me in s.dyn:
            D = me.cat(); Td, hd = tangents(D['P'], D['N'], D['UV'], D['F']); v = np.zeros(len(D['P']), DVTX)
            v['v']['p'] = D['P']; v['v']['n'] = D['N']; v['v']['t'] = Td; v['v']['uv'] = D['UV']; v['v']['c'][:, :3] = D['C']; v['v']['c'][:, 3] = 255; v['v']['ao'] = D['AO']; v['v']['hand'] = np.where(hd, 255, 0)
            v['bi'] = D['BI']; v['bw'] = D['BW']; t = np.zeros((len(D['F']), 4), np.uint32); t[:, :3] = D['F']; t[:, 3] = D['M']
            dv.append(v); dt.append(t); ob.append(struct.pack('<4I', dtb, len(t), dvb, len(v))); dvb += len(v); dtb += len(t)
        dv = np.concatenate(dv) if dv else np.zeros(0, DVTX); dt = np.concatenate(dt) if dt else np.zeros((0, 4), np.uint32)
        hdr = np.zeros(16, '<i4'); hdr[:10] = [0x31574d56, len(verts), len(tris), len(chunks), len(s.mats), len(s.tex), len(dv), len(dt), len(s.dyn), s.nbones]
        with open(path, 'wb') as f:
            f.write(hdr.tobytes())
            for a in s.tex: f.write(struct.pack('<2i', a.shape[1], a.shape[0])); f.write(a.tobytes())
            f.write(np.array(s.mats, '<f4').tobytes()); f.write(verts.tobytes()); f.write(tris.astype('<u4').tobytes()); f.write(b''.join(chunks)); f.write(dv.tobytes()); f.write(dt.astype('<u4').tobytes()); f.write(b''.join(ob))
        print(f'world.bin: {len(verts)} verts {len(tris)} tris {len(chunks)} chunks; dyn {len(dv)} verts {len(dt)} tris; {len(s.mats)} mats {len(s.tex)} tex; {os.path.getsize(path)/1e6:.0f} MB')

def frame_bytes(params, lights, palette, vis, sprites, npal):
    P = np.zeros(96, '<f4')
    for k, v in params.items():
        off = PRM[k]; a = np.atleast_1d(np.asarray(v, np.float32)); P[off:off + len(a)] = a
    lights = np.zeros((0, 8), '<f4') if lights is None or len(lights) == 0 else np.asarray(lights, '<f4').reshape(-1, 8)
    pal = np.zeros((npal, 3, 4), '<f4'); pal[:len(palette)] = palette[:npal]
    vis = np.asarray(vis, np.uint8); vp = np.zeros(((len(vis) + 3) // 4) * 4, np.uint8); vp[:len(vis)] = vis
    sp = np.zeros((0, 12), '<f4') if sprites is None or len(sprites) == 0 else np.asarray(sprites, '<f4').reshape(-1, 12)
    return b''.join([struct.pack('<i', 0x314d5246), P.tobytes(), struct.pack('<i', len(lights)), lights.tobytes(), struct.pack('<i', npal), pal.tobytes(), struct.pack('<i', len(vis)), vp.tobytes(), struct.pack('<i', len(sp)), sp.tobytes()])
