"""
High-detail procedural 3D Dark Fantasy Palace Grounds & Interactive Prop Builder
for "Dark Serenity".
Constructs true sculpted architectural geometry (pointed Gothic arches, ribbed vaults,
fluted columns with plinths & capitals, multi-tier Baroque fountain, carved stone bench,
arched viaduct bridge, curved multi-branch ancient oaks with 3D-bent foliage cards,
grand double doors, crystal chandeliers, banquet hall with candelabras/wine/goblets,
cathedral sunset windows with articulated pleated velvet curtains, overlook terrace,
high palace spire parapet, FFXIV/Castlevania colossal towers, and distant horizon landmarks).
"""
import math, os, pickle
import numpy as np
from estate_map import (
    FOUNTAIN_POS, BENCH_POS, BENCH_YAW, DOORS_Z, DOORS_Y, DOOR_HALF_W,
    DINING_TABLE_POS, WINE_PICKUP_POS, CURTAIN_WIN_POS, BALCONY_CENTER, ROOF_CENTER,
    ground_height
)

CACHE_PATH = "/tmp/work/cache/world_meshes.pkl"

class MeshBatch:
    """Accumulates triangles with positions, normals, tangents, and UVs per material bucket."""
    def __init__(self):
        self.buckets = {}

    def _get(self, mat):
        if mat not in self.buckets:
            self.buckets[mat] = {"p": [], "n": [], "u": [], "t": []}
        return self.buckets[mat]

    def add_mesh(self, mat, verts, normals, uvs, tris):
        b = self._get(mat)
        base = sum(len(a) for a in b["p"])
        b["p"].append(np.asarray(verts, dtype=np.float32))
        b["n"].append(np.asarray(normals, dtype=np.float32))
        b["u"].append(np.asarray(uvs, dtype=np.float32))
        b["t"].append(np.asarray(tris, dtype=np.uint32) + base)

    def add_box(self, mat, cx, cy, cz, sx, sy, sz, uv_scale=0.25, rot_y=0.0):
        hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
        faces = [
            ([(-hx,-hy, hz),( hx,-hy, hz),( hx, hy, hz),(-hx, hy, hz)], (0,0,1), sx, sy),
            ([( hx,-hy,-hz),(-hx,-hy,-hz),(-hx, hy,-hz),( hx, hy,-hz)], (0,0,-1), sx, sy),
            ([( hx,-hy, hz),( hx,-hy,-hz),( hx, hy,-hz),( hx, hy, hz)], (1,0,0), sz, sy),
            ([(-hx,-hy,-hz),(-hx,-hy, hz),(-hx, hy, hz),(-hx, hy,-hz)], (-1,0,0), sz, sy),
            ([(-hx, hy, hz),( hx, hy, hz),( hx, hy,-hz),(-hx, hy,-hz)], (0,1,0), sx, sz),
            ([(-hx,-hy,-hz),( hx,-hy,-hz),( hx,-hy, hz),(-hx,-hy, hz)], (0,-1,0), sx, sz),
        ]
        ca, sa = math.cos(rot_y), math.sin(rot_y)
        verts, norms, uvs, tris = [], [], [], []
        for fi, (pts, n, wu, hu) in enumerate(faces):
            base = fi * 4
            for pi, (x, y, z) in enumerate(pts):
                rx = x * ca + z * sa + cx
                rz = -x * sa + z * ca + cz
                verts.append((rx, y + cy, rz))
                rn = (n[0] * ca + n[2] * sa, n[1], -n[0] * sa + n[2] * ca)
                norms.append(rn)
            us, vs = wu * uv_scale, hu * uv_scale
            uvs.extend([(0, vs), (us, vs), (us, 0), (0, 0)])
            tris.extend([(base, base + 1, base + 2), (base, base + 2, base + 3)])
        self.add_mesh(mat, verts, norms, uvs, tris)

    def add_lathe(self, mat, cx, cy, cz, profile, segs=18, uv_u_rep=1.0, uv_v_scale=0.5, rot_x=0.0, rot_z=0.0):
        """
        Smooth revolved sculptural geometry from list of (radius, y_local) pairs.
        Computes smooth analytical surface normals along profile.
        """
        n_ring = len(profile)
        verts, norms, uvs, tris = [], [], [], []
        # Compute 2D profile normals
        p_nrm = []
        for i in range(n_ring):
            r0, y0 = profile[max(0, i - 1)]
            r1, y1 = profile[min(n_ring - 1, i + 1)]
            dr, dy = r1 - r0, y1 - y0
            # Outward normal for ascending y is (+dy, -dr)
            nr, ny = dy, -dr
            ln = math.hypot(nr, ny) + 1e-8
            p_nrm.append((nr / ln, ny / ln))

        # Rotation matrix if tilted
        cxr, sxr = math.cos(rot_x), math.sin(rot_x)
        czr, szr = math.cos(rot_z), math.sin(rot_z)
        def xform(x, y, z):
            # rot Z then rot X
            x1 = x * czr - y * szr; y1 = x * szr + y * czr; z1 = z
            y2 = y1 * cxr - z1 * sxr; z2 = y1 * sxr + z1 * cxr
            return x1, y2, z2

        v_dist = 0.0
        for ri, (rad, yl) in enumerate(profile):
            if ri > 0:
                v_dist += math.hypot(rad - profile[ri - 1][0], yl - profile[ri - 1][1])
            nr, ny = p_nrm[ri]
            for s in range(segs + 1):
                a = 2.0 * math.pi * s / segs
                ca, sa = math.cos(a), math.sin(a)
                px, py, pz = xform(rad * ca, yl, rad * sa)
                nx, ny2, nz = xform(nr * ca, ny, nr * sa)
                verts.append((cx + px, cy + py, cz + pz))
                norms.append((nx, ny2, nz))
                uvs.append((uv_u_rep * s / segs, -v_dist * uv_v_scale))

        stride = segs + 1
        for ri in range(n_ring - 1):
            for s in range(segs):
                i0 = ri * stride + s
                i1 = i0 + 1
                i2 = (ri + 1) * stride + s
                i3 = i2 + 1
                tris.append((i0, i2, i1))
                tris.append((i1, i2, i3))
        self.add_mesh(mat, verts, norms, uvs, tris)

    def add_gothic_arch(self, mat, cx, y_base, cz, span, pillar_h, arch_h, depth, thickness, rot_y=0.0, segs=12):
        """True sculpted 3D pointed Gothic ogive arch with depth and carved voussoir thickness."""
        hw = span * 0.5
        inner_pts = []
        outer_pts = []
        # Left rise to pointed apex
        for i in range(segs + 1):
            t = i / segs
            ix = -hw * (math.cos(t * math.pi * 0.5) ** 1.15)
            iy = pillar_h + arch_h * (math.sin(t * math.pi * 0.5) ** 0.85)
            ox = -(hw + thickness) * (math.cos(t * math.pi * 0.5) ** 1.15)
            oy = pillar_h + (arch_h + thickness) * (math.sin(t * math.pi * 0.5) ** 0.85)
            inner_pts.append((ix, iy)); outer_pts.append((ox, oy))
        # Right descent from apex
        for i in range(1, segs + 1):
            t = i / segs
            ix = hw * (math.sin(t * math.pi * 0.5) ** 1.15)
            iy = pillar_h + arch_h * (math.cos(t * math.pi * 0.5) ** 0.85)
            ox = (hw + thickness) * (math.sin(t * math.pi * 0.5) ** 1.15)
            oy = pillar_h + (arch_h + thickness) * (math.cos(t * math.pi * 0.5) ** 0.85)
            inner_pts.append((ix, iy)); outer_pts.append((ox, oy))

        ca, sa = math.cos(rot_y), math.sin(rot_y)
        def xf(x, y, z):
            return (cx + x * ca + z * sa, y_base + y, cz - x * sa + z * ca)
        def xfn(nx, ny, nz):
            return (nx * ca + nz * sa, ny, -nx * sa + nz * ca)

        hd = depth * 0.5
        verts, norms, uvs, tris = [], [], [], []
        npts = len(inner_pts)
        # Front face, back face, inner soffit, outer extrados
        for k in range(npts - 1):
            ix0, iy0 = inner_pts[k]; ix1, iy1 = inner_pts[k + 1]
            ox0, oy0 = outer_pts[k]; ox1, oy1 = outer_pts[k + 1]
            u0, u1 = k * 0.35, (k + 1) * 0.35
            # Front (+hd)
            b = len(verts)
            verts.extend([xf(ix0,iy0,hd), xf(ox0,oy0,hd), xf(ox1,oy1,hd), xf(ix1,iy1,hd)])
            norms.extend([xfn(0,0,1)] * 4)
            uvs.extend([(u0,0),(u0,0.5),(u1,0.5),(u1,0)])
            tris.extend([(b,b+1,b+2),(b,b+2,b+3)])
            # Back (-hd)
            b = len(verts)
            verts.extend([xf(ix0,iy0,-hd), xf(ix1,iy1,-hd), xf(ox1,oy1,-hd), xf(ox0,oy0,-hd)])
            norms.extend([xfn(0,0,-1)] * 4)
            uvs.extend([(u0,0),(u1,0),(u1,0.5),(u0,0.5)])
            tris.extend([(b,b+1,b+2),(b,b+2,b+3)])
            # Inner soffit
            tx, ty = ix1 - ix0, iy1 - iy0
            ln = math.hypot(tx, ty) + 1e-8
            inx, iny = ty / ln, -tx / ln  # inward normal
            b = len(verts)
            verts.extend([xf(ix0,iy0,-hd), xf(ix0,iy0,hd), xf(ix1,iy1,hd), xf(ix1,iy1,-hd)])
            norms.extend([xfn(inx,iny,0)] * 4)
            uvs.extend([(u0,0),(u0,depth*0.3),(u1,depth*0.3),(u1,0)])
            tris.extend([(b,b+1,b+2),(b,b+2,b+3)])
            # Outer extrados
            b = len(verts)
            verts.extend([xf(ox0,oy0,hd), xf(ox0,oy0,-hd), xf(ox1,oy1,-hd), xf(ox1,oy1,hd)])
            norms.extend([xfn(-inx,-iny,0)] * 4)
            uvs.extend([(u0,0),(u0,depth*0.3),(u1,depth*0.3),(u1,0)])
            tris.extend([(b,b+1,b+2),(b,b+2,b+3)])
        self.add_mesh(mat, verts, norms, uvs, tris)

    def add_curved_tube(self, mat, pts, radii, segs=8, uv_v_scale=0.6):
        """Organic multi-segment curved tapering tube (ancient oak trunks, gnarled branches, wand)."""
        verts, norms, uvs, tris = [], [], [], []
        n = len(pts)
        v_acc = 0.0
        prev_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        for i in range(n):
            p = np.asarray(pts[i], dtype=np.float32)
            if i > 0:
                v_acc += float(np.linalg.norm(p - np.asarray(pts[i - 1], dtype=np.float32)))
            if i == 0:
                tang = np.asarray(pts[1], dtype=np.float32) - p
            elif i == n - 1:
                tang = p - np.asarray(pts[i - 1], dtype=np.float32)
            else:
                tang = np.asarray(pts[i + 1], dtype=np.float32) - np.asarray(pts[i - 1], dtype=np.float32)
            tang /= (np.linalg.norm(tang) + 1e-8)
            if abs(float(np.dot(tang, prev_up))) > 0.94:
                prev_up = np.array([1.0, 0.0, 0.0], dtype=np.float32)
            side = np.cross(tang, prev_up); side /= (np.linalg.norm(side) + 1e-8)
            up = np.cross(side, tang); up /= (np.linalg.norm(up) + 1e-8)
            prev_up = up
            r = radii[i]
            for s in range(segs + 1):
                a = 2.0 * math.pi * s / segs
                d = side * math.cos(a) + up * math.sin(a)
                verts.append(tuple(p + d * r))
                norms.append(tuple(d))
                uvs.append((s / segs, v_acc * uv_v_scale))
        stride = segs + 1
        for i in range(n - 1):
            for s in range(segs):
                i0 = i * stride + s; i1 = i0 + 1
                i2 = (i + 1) * stride + s; i3 = i2 + 1
                tris.append((i0, i2, i1)); tris.append((i1, i2, i3))
        self.add_mesh(mat, verts, norms, uvs, tris)

    def add_bent_foliage_card(self, mat, cx, cy, cz, size, yaw, pitch, bend=0.28):
        """3D curved / domed foliage sprite card (4x4 grid bent in 3D for rich volume from all angles)."""
        verts, norms, uvs, tris = [], [], [], []
        cyw, syw = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)
        N = 3
        for j in range(N + 1):
            v = j / N
            ly = (v - 0.5) * size
            for i in range(N + 1):
                u = i / N
                lx = (u - 0.5) * size
                # 3D parabolic dome bend
                r2 = (u - 0.5) ** 2 + (v - 0.5) ** 2
                lz = -bend * size * r2 * 2.5
                # Tilt pitch then yaw
                y1 = ly * cp - lz * sp; z1 = ly * sp + lz * cp; x1 = lx
                rx = x1 * cyw + z1 * syw; rz = -x1 * syw + z1 * cyw
                verts.append((cx + rx, cy + y1, cz + rz))
                # Soft outward canopy normal
                nx, ny, nz = (u - 0.5) * 0.7, 0.75 + (v - 0.5) * 0.35, 0.5
                ln = math.sqrt(nx*nx + ny*ny + nz*nz)
                norms.append((nx/ln, ny/ln, nz/ln))
                uvs.append((u, 1.0 - v))
        stride = N + 1
        for j in range(N):
            for i in range(N):
                i0 = j * stride + i; i1 = i0 + 1; i2 = (j + 1) * stride + i; i3 = i2 + 1
                tris.extend([(i0, i1, i3), (i0, i3, i2)])
        self.add_mesh(mat, verts, norms, uvs, tris)

    def finalize(self):
        out = {}
        for mat, b in self.buckets.items():
            pos = np.concatenate(b["p"], axis=0).astype(np.float32)
            nrm = np.concatenate(b["n"], axis=0).astype(np.float32)
            uv = np.concatenate(b["u"], axis=0).astype(np.float32)
            tris = np.concatenate(b["t"], axis=0).astype(np.uint32)
            # Normalize normals
            nl = np.linalg.norm(nrm, axis=1, keepdims=True)
            nrm = np.where(nl > 1e-6, nrm / np.maximum(nl, 1e-6), np.array([0, 1, 0], dtype=np.float32))
            # Compute vertex tangents
            tan = np.zeros_like(pos)
            p0 = pos[tris[:, 0]]; p1 = pos[tris[:, 1]]; p2 = pos[tris[:, 2]]
            u0 = uv[tris[:, 0]]; u1 = uv[tris[:, 1]]; u2 = uv[tris[:, 2]]
            e1 = p1 - p0; e2 = p2 - p0
            du1 = u1[:, 0] - u0[:, 0]; dv1 = u1[:, 1] - u0[:, 1]
            du2 = u2[:, 0] - u0[:, 0]; dv2 = u2[:, 1] - u0[:, 1]
            det = du1 * dv2 - du2 * dv1
            inv_det = np.where(np.abs(det) > 1e-8, 1.0 / np.where(np.abs(det) > 1e-8, det, 1.0), 0.0)
            tv = (e1 * dv2[:, None] - e2 * dv1[:, None]) * inv_det[:, None]
            np.add.at(tan, tris[:, 0], tv); np.add.at(tan, tris[:, 1], tv); np.add.at(tan, tris[:, 2], tv)
            tan = tan - nrm * (tan * nrm).sum(axis=1, keepdims=True)
            tl = np.linalg.norm(tan, axis=1, keepdims=True)
            fb = np.cross(nrm, np.array([0, 0, 1], dtype=np.float32))
            fl = np.linalg.norm(fb, axis=1, keepdims=True)
            fb = np.where(fl > 1e-4, fb / np.maximum(fl, 1e-4), np.array([1, 0, 0], dtype=np.float32))
            tan = np.where(tl > 1e-5, tan / np.maximum(tl, 1e-5), fb)
            out[mat] = {"pos": pos, "nrm": nrm, "tan": tan, "uv": uv, "tris": tris}
        return out

def add_fluted_column(mb, x, y_base, z, height=12.0, radius=0.65, mat_stone="gothic_stone", mat_gold="gold_filigree"):
    """Sculpted Gothic/Corinthian column with stepped plinth, torus base, tapered shaft, carved capital & gold ring."""
    prof = [
        (radius * 1.65, 0.0), (radius * 1.65, 0.45), (radius * 1.42, 0.58),
        (radius * 1.32, 0.85), (radius * 1.12, 1.08),
        (radius * 1.02, 1.30), (radius * 0.90, height - 1.35),
        (radius * 1.15, height - 1.10), (radius * 1.48, height - 0.55),
        (radius * 1.68, height - 0.25), (radius * 1.68, height),
    ]
    mb.add_lathe(mat_stone, x, y_base, z, prof, segs=16, uv_u_rep=2.0, uv_v_scale=0.3)
    # Antique gold collar bands near base and capital
    for gy in (1.18, height - 1.20):
        mb.add_lathe(mat_gold, x, y_base + gy, z, [
            (radius * 1.04, 0.0), (radius * 1.16, 0.08), (radius * 1.16, 0.20), (radius * 1.04, 0.28)
        ], segs=16, uv_u_rep=2.0, uv_v_scale=1.0)

def add_balustrade_run(mb, x0, z0, x1, z1, y0, y1, height=1.35, spacing=1.35):
    """Carved Gothic stone balustrade with plinth, turned balusters, and beveled handrail."""
    dx, dz = x1 - x0, z1 - z0
    length = math.hypot(dx, dz)
    if length < 0.2: return
    yaw = math.atan2(dx, dz)
    # Sample along run for curved bridge or straight rail
    n_bal = max(2, int(round(length / spacing)))
    # Top rail & bottom plinth segments
    n_seg = max(1, int(round(length / 2.0)))
    for i in range(n_seg):
        t0, t1 = i / n_seg, (i + 1) / n_seg
        xm = x0 + dx * (t0 + t1) * 0.5
        zm = z0 + dz * (t0 + t1) * 0.5
        ym = y0 + (y1 - y0) * (t0 + t1) * 0.5
        seg_l = length / n_seg + 0.06
        mb.add_box("gothic_stone", xm, ym + 0.14, zm, 0.42, 0.28, seg_l, 0.35, rot_y=yaw)
        mb.add_box("gothic_stone", xm, ym + height, zm, 0.48, 0.18, seg_l, 0.35, rot_y=yaw)
        mb.add_box("gold_filigree", xm, ym + height + 0.10, zm, 0.14, 0.04, seg_l, 0.5, rot_y=yaw)
    # Turned stone balusters
    bal_prof = [(0.14, 0.26), (0.09, 0.42), (0.14, 0.72), (0.08, 1.04), (0.13, height - 0.08)]
    for i in range(n_bal + 1):
        t = i / n_bal
        bx = x0 + dx * t; bz = z0 + dz * t; by = y0 + (y1 - y0) * t
        if i in (0, n_bal) or (i % 5 == 0):
            # Carved square pier with finial urn
            mb.add_box("gothic_stone", bx, by + height * 0.55, bz, 0.56, height * 1.15, 0.56, 0.35, rot_y=yaw)
            mb.add_lathe("gothic_stone", bx, by + height * 1.12, bz,
                         [(0.24, 0.0), (0.12, 0.14), (0.24, 0.32), (0.16, 0.52), (0.02, 0.74)], segs=12)
        else:
            mb.add_lathe("gothic_stone", bx, by, bz, bal_prof, segs=10)

def add_gothic_lantern(mb, x, y, z, flame_list, scale=1.0):
    """Wrought-iron & antique gold Gothic lamp post / brazier pier with glowing flame point."""
    s = scale
    prof = [
        (0.32*s, 0.0), (0.28*s, 0.4*s), (0.14*s, 0.7*s),
        (0.10*s, 2.8*s), (0.22*s, 3.1*s), (0.12*s, 3.25*s),
    ]
    mb.add_lathe("dark_iron", x, y, z, prof, segs=10)
    # Lantern cage finial cap
    mb.add_lathe("gold_filigree", x, y + 3.25*s, z, [
        (0.30*s, 0.0), (0.34*s, 0.10*s), (0.28*s, 0.14*s)
    ], segs=8)
    mb.add_lathe("gold_filigree", x, y + 3.92*s, z, [
        (0.36*s, 0.0), (0.22*s, 0.25*s), (0.02*s, 0.58*s)
    ], segs=8)
    # Four slender corner struts around flame glass
    for a in (0.0, math.pi*0.5, math.pi, math.pi*1.5):
        mb.add_box("dark_iron", x + math.cos(a)*0.24*s, y + 3.60*s, z + math.sin(a)*0.24*s, 0.04*s, 0.65*s, 0.04*s)
    # Glowing lantern glass core
    mb.add_lathe("lantern_glow", x, y + 3.35*s, z, [
        (0.18*s, 0.0), (0.22*s, 0.26*s), (0.18*s, 0.54*s)
    ], segs=10)
    flame_list.append((x, y + 3.62*s, z, 0.42*s))

def add_ancient_oak(mb, x, y, z, scale=1.0, seed=1):
    """Massive gnarled dark-fantasy ancient oak with curving roots, twisting branches, and dense 3D-bent leaf canopy."""
    rng = np.random.default_rng(seed)
    s = scale
    # Gnarled curving main trunk
    lean_x = rng.uniform(-0.8, 0.8) * s
    lean_z = rng.uniform(-0.8, 0.8) * s
    trunk_pts = [
        (x, y - 0.4, z),
        (x + lean_x * 0.15, y + 1.8 * s, z + lean_z * 0.15),
        (x + lean_x * 0.45, y + 4.2 * s, z + lean_z * 0.40),
        (x + lean_x * 0.85, y + 6.8 * s, z + lean_z * 0.75),
        (x + lean_x * 1.05, y + 9.4 * s, z + lean_z * 0.90),
    ]
    trunk_r = [1.45 * s, 0.98 * s, 0.78 * s, 0.58 * s, 0.34 * s]
    mb.add_curved_tube("oak_bark", trunk_pts, trunk_r, segs=10)

    # Flared buttress roots gripping the riverbank soil
    for k in range(5):
        a = 2 * math.pi * k / 5.0 + rng.uniform(-0.25, 0.25)
        rpts = [
            (x + math.cos(a) * 0.5 * s, y + 1.5 * s, z + math.sin(a) * 0.5 * s),
            (x + math.cos(a) * 1.45 * s, y + 0.45 * s, z + math.sin(a) * 1.45 * s),
            (x + math.cos(a) * 2.55 * s, y - 0.35 * s, z + math.sin(a) * 2.55 * s),
        ]
        mb.add_curved_tube("oak_bark", rpts, [0.42 * s, 0.28 * s, 0.12 * s], segs=7)

    # 7 sweeping gnarled primary limbs + secondary twigs + rich 3D-bent leaf clusters
    crown_base = trunk_pts[3]
    for b in range(7):
        ang = 2 * math.pi * b / 7.0 + rng.uniform(-0.28, 0.28)
        reach = rng.uniform(4.2, 6.8) * s
        rise = rng.uniform(2.6, 5.2) * s
        p0 = crown_base if b < 5 else trunk_pts[4]
        p1 = (p0[0] + math.cos(ang) * reach * 0.45, p0[1] + rise * 0.55, p0[2] + math.sin(ang) * reach * 0.45)
        p2 = (p0[0] + math.cos(ang) * reach, p0[1] + rise, p0[2] + math.sin(ang) * reach)
        mb.add_curved_tube("oak_bark", [p0, p1, p2], [0.36 * s, 0.22 * s, 0.09 * s], segs=7)

        # Layered 3D-bent foliage cards clustered volumetrically around each limb tip & mid-branch
        for c_pt, n_cards, rad in [(p2, 7, 2.5 * s), (p1, 4, 2.0 * s)]:
            for _ in range(n_cards):
                ca = rng.uniform(0, 2 * math.pi)
                cr = rng.uniform(0.2, rad)
                cy_off = rng.uniform(-0.7, 1.3) * s
                mb.add_bent_foliage_card(
                    "oak_foliage",
                    c_pt[0] + math.cos(ca) * cr,
                    c_pt[1] + cy_off,
                    c_pt[2] + math.sin(ca) * cr,
                    size=rng.uniform(3.2, 4.8) * s,
                    yaw=rng.uniform(0, 2 * math.pi),
                    pitch=rng.uniform(-0.55, 0.55),
                    bend=0.30,
                )
    # Upper crown dome clusters
    top = trunk_pts[4]
    for _ in range(10):
        ca = rng.uniform(0, 2 * math.pi)
        cr = rng.uniform(0.0, 3.2 * s)
        mb.add_bent_foliage_card(
            "oak_foliage",
            top[0] + math.cos(ca) * cr,
            top[1] + rng.uniform(1.0, 3.6) * s,
            top[2] + math.sin(ca) * cr,
            size=rng.uniform(3.6, 5.2) * s,
            yaw=rng.uniform(0, 2 * math.pi),
            pitch=rng.uniform(-0.6, 0.4),
            bend=0.34,
        )

def add_ornate_fountain(mb, cx, cy, cz):
    """Multi-tier sculpted Baroque-Gothic stone fountain with octagonal basin, carved pedestals, gold rim & shimmering water."""
    # Stepped octagonal basin rim & inner floor
    basin_prof = [
        (4.15, 0.0), (4.15, 0.22), (3.85, 0.30), (3.85, 0.92),
        (3.98, 1.05), (3.65, 1.08), (3.45, 0.96), (3.45, 0.28), (0.05, 0.28)
    ]
    mb.add_lathe("gothic_stone", cx, cy, cz, basin_prof, segs=16, uv_u_rep=4.0, uv_v_scale=0.5)
    # Gold inlaid trim ring around upper basin lip
    mb.add_lathe("gold_filigree", cx, cy + 1.05, cz, [(3.98, 0.0), (3.92, 0.06), (3.68, 0.06), (3.64, 0.0)], segs=16)

    # Central multi-tier sculpted scalloped fountain spire (3 stacked bowls + Gothic finial!)
    spire_prof = [
        (1.25, 0.25), (1.10, 0.65), (0.72, 1.25), (0.62, 1.95),
        # Tier 1 wide scalloped bowl
        (1.95, 2.22), (2.05, 2.48), (1.88, 2.52), (1.72, 2.34), (0.55, 2.20),
        # Mid shaft
        (0.50, 2.65), (0.38, 3.35),
        # Tier 2 upper bowl
        (1.20, 3.58), (1.28, 3.78), (1.14, 3.82), (0.98, 3.66), (0.32, 3.55),
        # Finial spire tip
        (0.28, 4.15), (0.42, 4.45), (0.16, 4.88), (0.02, 5.45)
    ]
    mb.add_lathe("gothic_stone", cx, cy, cz, spire_prof, segs=20, uv_u_rep=2.0, uv_v_scale=0.45)
    # Gold bowl rims & finial ornament
    mb.add_lathe("gold_filigree", cx, cy + 2.46, cz, [(2.06, 0.0), (2.06, 0.08), (1.88, 0.08)], segs=20)
    mb.add_lathe("gold_filigree", cx, cy + 3.76, cz, [(1.29, 0.0), (1.29, 0.07), (1.14, 0.07)], segs=20)
    mb.add_lathe("gold_filigree", cx, cy + 4.35, cz, [(0.44, 0.0), (0.32, 0.22), (0.04, 1.12)], segs=14)

    # Water discs in basin and bowls (uses animated reflective water shader!)
    for wy, wr in [(0.86, 3.52), (2.40, 1.82), (3.70, 1.08)]:
        verts, norms, uvs, tris = [(cx, cy + wy, cz)], [(0, 1, 0)], [(0.5, 0.5)], []
        segs = 20
        for s in range(segs):
            a = 2 * math.pi * s / segs
            verts.append((cx + math.cos(a) * wr, cy + wy, cz + math.sin(a) * wr))
            norms.append((0, 1, 0))
            uvs.append((0.5 + 0.5 * math.cos(a), 0.5 + 0.5 * math.sin(a)))
        for s in range(segs):
            tris.append((0, 1 + s, 1 + (s + 1) % segs))
        mb.add_mesh("water", verts, norms, uvs, tris)

    # Graceful translucent arcing water streams cascading from upper bowl -> lower bowl -> basin
    for tier_r0, tier_y0, tier_r1, tier_y1, n_str in [(1.18, 3.74, 1.55, 2.42, 8), (1.96, 2.46, 2.75, 0.88, 12)]:
        for k in range(n_str):
            a = 2 * math.pi * k / n_str
            pts = []
            for j in range(6):
                u = j / 5.0
                r = tier_r0 + (tier_r1 - tier_r0) * u
                yy = tier_y0 + (tier_y1 - tier_y0) * (u * u)
                pts.append((cx + math.cos(a) * r, cy + yy, cz + math.sin(a) * r))
            mb.add_curved_tube("water", pts, [0.035, 0.03, 0.03, 0.035, 0.045, 0.055], segs=5)

def add_stone_bench(mb, cx, cy, cz, yaw=0.0):
    """Carved Gothic stone courtyard bench (seat surface at cy + 0.88, length 3.2)."""
    ca, sa = math.cos(yaw), math.sin(yaw)
    def place_box(mat, lx, ly, lz, sx, sy, sz):
        wx = cx + lx * ca + lz * sa
        wz = cz - lx * sa + lz * ca
        mb.add_box(mat, wx, cy + ly, wz, sx, sy, sz, 0.45, rot_y=yaw)

    # Seat slab (top at y = 0.88!)
    place_box("gothic_stone", 0.0, 0.80, 0.0, 3.2, 0.16, 1.05)
    place_box("gold_filigree", 0.0, 0.885, 0.46, 3.22, 0.025, 0.06)
    # Sculpted curved stone pedestal legs
    for lx in (-1.25, 1.25):
        place_box("gothic_stone", lx, 0.36, 0.0, 0.38, 0.72, 0.92)
        place_box("gothic_stone", lx, 0.08, 0.0, 0.52, 0.16, 1.12)
        # Carved scrolled armrests
        place_box("gothic_stone", lx * 1.12, 1.12, 0.0, 0.24, 0.50, 0.96)
        place_box("gold_filigree", lx * 1.12, 1.39, 0.0, 0.26, 0.05, 0.98)
    # Ornate Gothic carved backrest with pointed relief piers
    place_box("gothic_stone", 0.0, 1.38, -0.46, 3.2, 1.02, 0.16)
    place_box("gold_filigree", 0.0, 1.91, -0.46, 3.3, 0.07, 0.20)
    for lx in (-1.42, 0.0, 1.42):
        place_box("gothic_stone", lx, 1.42, -0.46, 0.28, 1.12, 0.24)
        wx = cx + lx * ca + (-0.46) * sa
        wz = cz - lx * sa + (-0.46) * ca
        mb.add_lathe("gold_filigree", wx, cy + 1.96, wz, [(0.14, 0.0), (0.09, 0.14), (0.02, 0.34)], segs=10)

def add_chandelier(mb, cx, y_ceil, cz, drop=5.5, radius=2.6, flame_list=None):
    """Opulent baroque-gothic gilded chandelier with sweeping curved candle arms & crystal drops."""
    y_bot = y_ceil - drop
    # Suspension chain & ornate central finial body
    mb.add_lathe("gold_filigree", cx, y_bot, cz, [
        (0.02, -0.65), (0.28, -0.22), (0.48, 0.12), (0.34, 0.45),
        (0.18, 0.95), (0.32, 1.35), (0.10, 1.65), (0.07, drop), (0.45, drop),
    ], segs=14)
    # Two concentric gilded filigree rings
    for rr, ry in [(radius, y_bot + 0.45), (radius * 0.58, y_bot + 1.25)]:
        n_arms = 10 if rr > 2.0 else 6
        for k in range(n_arms):
            a = 2 * math.pi * k / n_arms
            # Sweeping curved branch arm from center to candle sconce
            p0 = (cx + math.cos(a) * 0.22, ry + 0.18, cz + math.sin(a) * 0.22)
            p1 = (cx + math.cos(a) * rr * 0.55, ry - 0.38, cz + math.sin(a) * rr * 0.55)
            p2 = (cx + math.cos(a) * rr, ry + 0.05, cz + math.sin(a) * rr)
            mb.add_curved_tube("gold_filigree", [p0, p1, p2], [0.055, 0.045, 0.038], segs=6)
            # Candle bobeche + wax candle
            mb.add_lathe("gold_filigree", p2[0], p2[1], p2[2], [(0.16, 0.0), (0.18, 0.06), (0.06, 0.09)], segs=8)
            mb.add_lathe("candle_wax", p2[0], p2[1] + 0.08, p2[2], [(0.05, 0.0), (0.048, 0.42), (0.01, 0.44)], segs=8)
            if flame_list is not None:
                flame_list.append((p2[0], p2[1] + 0.56, p2[2], 0.26))
            # Crystal pendant teardrop beneath each arm
            mb.add_lathe("crystal_glass", p2[0], p2[1] - 0.36, p2[2],
                         [(0.01, 0.0), (0.09, 0.14), (0.03, 0.34)], segs=6)

def add_candelabra(mb, cx, cy, cz, flame_list, arms=5, scale=1.0):
    """Ornate gothic gilded multi-arm candelabra with ivory wax candles & dynamic flame anchors."""
    s = scale
    mb.add_lathe("gold_filigree", cx, cy, cz, [
        (0.24*s, 0.0), (0.20*s, 0.08*s), (0.07*s, 0.22*s),
        (0.05*s, 0.65*s), (0.11*s, 0.78*s), (0.04*s, 0.92*s), (0.10*s, 0.96*s)
    ], segs=12)
    # Center tall candle
    mb.add_lathe("candle_wax", cx, cy + 0.96*s, cz, [(0.045*s, 0.0), (0.042*s, 0.46*s), (0.01*s, 0.48*s)], segs=8)
    flame_list.append((cx, cy + 1.50*s, cz, 0.22*s))
    # Side curving candle arms
    for k in range(arms - 1):
        a = 2 * math.pi * k / max(1, arms - 1)
        p0 = (cx, cy + 0.65*s, cz)
        p1 = (cx + math.cos(a)*0.22*s, cy + 0.56*s, cz + math.sin(a)*0.22*s)
        p2 = (cx + math.cos(a)*0.34*s, cy + 0.84*s, cz + math.sin(a)*0.34*s)
        mb.add_curved_tube("gold_filigree", [p0, p1, p2], [0.03*s, 0.025*s, 0.022*s], segs=6)
        mb.add_lathe("gold_filigree", p2[0], p2[1], p2[2], [(0.09*s, 0.0), (0.04*s, 0.05*s)], segs=8)
        mb.add_lathe("candle_wax", p2[0], p2[1] + 0.04*s, p2[2], [(0.04*s, 0.0), (0.038*s, 0.36*s), (0.01*s, 0.38*s)], segs=8)
        flame_list.append((p2[0], p2[1] + 0.46*s, p2[2], 0.20*s))

def add_palace_tower(mb, cx, y_base, cz, radius, height, spire_h, has_windows=True):
    """Impossibly ornate Castlevania/FFXIV gothic spire tower with carved tiers, flying ribs & gilded needle finial."""
    # Octagonal/12-sided stone tower shaft (divided into architectural stories with stone belt courses!)
    n_tiers = max(2, int(height // 14))
    th = height / n_tiers
    for t in range(n_tiers):
        yb = y_base + t * th
        r_bot = radius * (1.0 - t * 0.05)
        r_top = radius * (1.0 - (t + 1) * 0.04)
        mat = "palace_facade" if has_windows else "gothic_stone"
        mb.add_lathe(mat, cx, yb, cz, [(r_bot, 0.0), (r_top, th - 0.8)], segs=12, uv_u_rep=3.0, uv_v_scale=0.14)
        # Projecting carved cornice ring & gold filigree band between stories
        mb.add_lathe("gothic_stone", cx, yb + th - 0.85, cz,
                     [(r_top, 0.0), (r_top * 1.14, 0.45), (r_top * 1.14, 0.85), (r_top, 0.92)], segs=12)
        mb.add_lathe("gold_filigree", cx, yb + th - 0.45, cz,
                     [(r_top * 1.15, 0.0), (r_top * 1.15, 0.22)], segs=12)
    # Steep Gothic conical/faceted slate spire with ornate gold ribs
    r_sp = radius * (1.0 - n_tiers * 0.04) * 1.08
    y_sp = y_base + height
    mb.add_lathe("dark_roof", cx, y_sp, cz, [
        (r_sp, 0.0), (r_sp * 0.72, spire_h * 0.32), (r_sp * 0.35, spire_h * 0.68), (0.05, spire_h)
    ], segs=12, uv_u_rep=4.0, uv_v_scale=0.25)
    # Gold spire needle finial + FFXIV floating filigree halo ring around tall towers!
    mb.add_lathe("gold_filigree", cx, y_sp + spire_h - 0.5, cz,
                 [(0.35, 0.0), (0.14, 1.2), (0.42, 2.2), (0.12, 3.2), (0.02, 6.5)], segs=10)
    # 4 corner gothic pinnacles around tower crown
    for k in range(4):
        a = k * math.pi * 0.5 + math.pi * 0.25
        px = cx + math.cos(a) * r_sp * 0.96; pz = cz + math.sin(a) * r_sp * 0.96
        mb.add_lathe("gothic_stone", px, y_sp - 1.5, pz,
                     [(0.65, 0.0), (0.55, 3.2), (0.68, 3.6), (0.04, 8.2)], segs=8)

def build_dynamic_props():
    """
    Build all articulated / hand-held 3D prop meshes in local space so renderer can animate
    hinges, curtains, pouring wine, rose, paper fan, and magic wand every single frame!
    """
    props = {}

    # 1. Grand Double Palace Doors (Left & Right leaves hinged cleanly at local x=0!)
    for side, sgn in [("door_left", +1.0), ("door_right", -1.0)]:
        mb = MeshBatch()
        w, h, d = DOOR_HALF_W, 6.8, 0.34
        # Door panel extends from x=0 to x=sgn*w
        cx = sgn * w * 0.5
        mb.add_box("carved_wood_door", cx, h * 0.5, 0.0, w, h, d, uv_scale=1.0 / w)
        # Override UVs cleanly so single carved door texture maps 0..1 across front/back!
        b = mb.buckets["carved_wood_door"]
        u = b["u"][0]
        # Re-map front (verts 0..3) and back (verts 4..7) to exact [0,1]x[0,1]
        u[0:4] = [(0, 1), (1, 1), (1, 0), (0, 0)] if sgn > 0 else [(1, 1), (0, 1), (0, 0), (1, 0)]
        u[4:8] = [(1, 1), (0, 1), (0, 0), (1, 0)] if sgn > 0 else [(0, 1), (1, 1), (1, 0), (0, 0)]
        # Heavy gilded door handle ring protruding on both sides
        hx = sgn * (w - 0.42)
        mb.add_lathe("gold_filigree", hx, 2.35, 0.22, [(0.16, -0.05), (0.18, 0.0), (0.16, 0.05)], segs=12, rot_x=math.pi*0.5)
        mb.add_lathe("gold_filigree", hx, 2.35, -0.22, [(0.16, -0.05), (0.18, 0.0), (0.16, 0.05)], segs=12, rot_x=math.pi*0.5)
        props[side] = mb.finalize()

    # 2. Articulated Pleated Velvet Window Curtain panel (local: width 3.2 along Z, height 7.4 along Y)
    mb = MeshBatch()
    nz, ny = 22, 16
    w_curt, h_curt = 3.2, 7.6
    verts, norms, uvs, tris = [], [], [], []
    for j in range(ny + 1):
        v = j / ny
        yy = (1.0 - v) * h_curt  # top at y=h_curt, bottom at y=0
        for i in range(nz + 1):
            u = i / nz
            zz = u * w_curt
            # Deep theatrical sinusoidal velvet pleats
            pleat = 0.22 * math.sin(u * math.pi * 10.0) * (0.4 + 0.6 * v)
            verts.append((pleat, yy, zz))
            dpleat = 0.22 * math.pi * 10.0 / w_curt * math.cos(u * math.pi * 10.0) * (0.4 + 0.6 * v)
            ln = math.hypot(1.0, dpleat)
            norms.append((-1.0 / ln, 0.0, dpleat / ln))
            uvs.append((u, v))
    stride = nz + 1
    for j in range(ny):
        for i in range(nz):
            i0 = j * stride + i; i1 = i0 + 1; i2 = (j + 1) * stride + i; i3 = i2 + 1
            tris.extend([(i0, i2, i1), (i1, i2, i3)])
    mb.add_mesh("velvet_curtain", verts, norms, uvs, tris)
    props["velvet_curtain"] = mb.finalize()

    # 3. Sculpted 3D Crimson Rose (local origin at stem grip mid-point, blooms upward along +Y)
    mb = MeshBatch()
    stem_pts = [(0.0, -0.22, 0.0), (0.015, 0.0, 0.01), (-0.01, 0.22, 0.02), (0.0, 0.42, 0.0)]
    mb.add_curved_tube("rose_stem", stem_pts, [0.014, 0.013, 0.012, 0.015], segs=7)
    # Two curved emerald rose leaves on stem
    for ly, la in [(0.12, 0.6), (0.24, -1.1)]:
        mb.add_bent_foliage_card("rose_leaf", math.cos(la)*0.07, ly, math.sin(la)*0.07, 0.14, la, 0.45, bend=0.25)
    # Multi-layer sculpted 3D crimson rose blossom cup (3 concentric cupped rings of petals!)
    mb.add_lathe("crimson_rose", 0.0, 0.42, 0.0, [
        (0.015, 0.0), (0.048, 0.025), (0.068, 0.075), (0.056, 0.125), (0.030, 0.115), (0.012, 0.065)
    ], segs=14)
    # Outer flared rose petals
    for k in range(7):
        a = 2 * math.pi * k / 7.0
        px, pz = math.cos(a) * 0.055, math.sin(a) * 0.055
        mb.add_bent_foliage_card("crimson_rose", px, 0.49, pz, 0.095, a + math.pi * 0.5, 0.35, bend=0.35)
    props["rose"] = mb.finalize()

    # 4. Pleated 3D Folding Paper Fan (origin at bottom pivot rivet, opens in XY plane!)
    mb = MeshBatch()
    n_ribs = 14
    r_in, r_out = 0.04, 0.48
    verts, norms, uvs, tris = [], [], [], []
    for i in range(n_ribs + 1):
        t = i / n_ribs
        ang = math.radians(15.0 + t * 150.0)  # 15 deg to 165 deg upward semicircle
        ca, sa = math.cos(ang), math.sin(ang)
        z_pleat = 0.018 if (i % 2 == 0) else -0.018
        # Inner pivot vertex and outer fan arc vertex
        verts.append((ca * r_in, sa * r_in, z_pleat * 0.25))
        verts.append((ca * r_out, sa * r_out, z_pleat))
        norms.append((0.0, 0.0, 1.0))
        norms.append((0.0, 0.0, 1.0))
        # Match paper_fan_rgba.png UV layout (pivot at (0.5, 1 - 40/512) = (0.5, 0.922))
        u_in = 0.5 + (ca * 0.04); v_in = 0.922 - (sa * 0.04)
        u_out = 0.5 + (ca * 0.43); v_out = 0.922 - (sa * 0.43)
        uvs.append((u_in, v_in))
        uvs.append((u_out, v_out))
    for i in range(n_ribs):
        i0, i1 = i * 2, i * 2 + 1
        i2, i3 = (i + 1) * 2, (i + 1) * 2 + 1
        tris.extend([(i0, i1, i3), (i0, i3, i2)])
    mb.add_mesh("paper_fan", verts, norms, uvs, tris)
    # Pivot rivet & ebony guard sticks
    mb.add_lathe("gold_filigree", 0.0, 0.0, 0.0, [(0.025, -0.02), (0.025, 0.02)], segs=10, rot_x=math.pi*0.5)
    props["paper_fan"] = mb.finalize()

    # 5. Dark-Fantasy Baroque Arcane Magic Wand (origin at grip, extends along +Y to tip at y=0.88)
    mb = MeshBatch()
    mb.add_lathe("dark_iron", 0.0, -0.18, 0.0, [
        (0.028, 0.0), (0.022, 0.16), (0.036, 0.24), (0.020, 0.30), (0.015, 0.86), (0.026, 0.92)
    ], segs=12)
    # Ornate golden spiral guard & crescent moon halo at wand head (y=0.76..0.96)
    mb.add_lathe("gold_filigree", 0.0, 0.06, 0.0, [
        (0.032, 0.0), (0.055, 0.04), (0.032, 0.08)
    ], segs=12)
    # Crescent filigree frame around glowing arcane crystal
    c_pts = []
    for k in range(13):
        a = math.radians(-125 + k * 250 / 12.0)
        c_pts.append((math.sin(a) * 0.12, 0.84 + math.cos(a) * 0.12, 0.0))
    mb.add_curved_tube("gold_filigree", c_pts, [0.014] * len(c_pts), segs=7)
    # Glowing crimson-gold faceted arcane crystal gem floating at center of crescent (y=0.84!)
    mb.add_lathe("magic_crystal", 0.0, 0.77, 0.0, [
        (0.002, 0.0), (0.052, 0.07), (0.002, 0.15)
    ], segs=8)
    props["magic_wand"] = mb.finalize()

    # 6. Wine Bottle (dark emerald-obsidian glass + crimson foil neck + gold label band, origin at base y=0)
    mb = MeshBatch()
    mb.add_lathe("wine_bottle", 0.0, 0.0, 0.0, [
        (0.005, 0.0), (0.072, 0.0), (0.074, 0.26), (0.062, 0.33),
        (0.026, 0.39), (0.025, 0.52), (0.030, 0.54), (0.022, 0.54)
    ], segs=16)
    mb.add_lathe("gold_filigree", 0.0, 0.12, 0.0, [(0.076, 0.0), (0.076, 0.10)], segs=16)
    mb.add_lathe("crimson_rose", 0.0, 0.45, 0.0, [(0.028, 0.0), (0.031, 0.09)], segs=14)
    props["wine_bottle"] = mb.finalize()

    # 7. Crystal Wine Glass (goblet filled with ruby wine, origin at base y=0, stem grip y=0.14)
    mb = MeshBatch()
    mb.add_lathe("gold_filigree", 0.0, 0.0, 0.0, [
        (0.005, 0.0), (0.058, 0.0), (0.054, 0.014), (0.013, 0.032),
        (0.011, 0.17), (0.028, 0.19), (0.062, 0.23), (0.068, 0.26)
    ], segs=16)
    mb.add_lathe("crimson_wine", 0.0, 0.24, 0.0, [
        (0.058, 0.0), (0.072, 0.07), (0.064, 0.14), (0.004, 0.14)
    ], segs=16)
    mb.add_lathe("gold_filigree", 0.0, 0.38, 0.0, [(0.063, 0.0), (0.067, 0.015), (0.062, 0.025)], segs=16)
    props["wine_glass"] = mb.finalize()

    return props

def build_world(force=False):
    if os.path.exists(CACHE_PATH) and not force:
        with open(CACHE_PATH, "rb") as f:
            return pickle.load(f)

    mb = MeshBatch()
    flames = []       # (x, y, z, size)
    point_lights = [] # (x, y, z, r, g, b, radius, zone_tag)

    # =========================================================================
    # ZONE 1: ANCIENT OAKS & MISTY RIVERBANK (z = +58 .. +36)
    # =========================================================================
    # Reflective Dark River running East-West underneath the Gothic Bridge (z = +12 .. +44, y = -4.2)
    mb.add_box("water", 0.0, -4.2, 27.0, 260.0, 0.1, 36.0, uv_scale=0.06)
    # South riverbank ground & cobblestone approach path (z = +36 .. +72)
    mb.add_box("gothic_stone", 0.0, -2.5, 55.0, 220.0, 5.0, 38.0, uv_scale=0.10)
    mb.add_box("bridge_cobble", 0.0, 0.02, 48.0, 8.2, 0.08, 25.0, uv_scale=0.32)
    # Sloped dark stone embankment down to river edge at z = 36
    mb.add_box("gothic_stone", -42.0, -2.2, 36.5, 74.0, 4.4, 3.0, uv_scale=0.14)
    mb.add_box("gothic_stone", +42.0, -2.2, 36.5, 74.0, 4.4, 3.0, uv_scale=0.14)
    # Flanking wrought-iron gothic lanterns along riverbank approach
    for lx in (-4.4, 4.4):
        for lz in (52.0, 44.0, 37.2):
            add_gothic_lantern(mb, lx, 0.0, lz, flames, scale=1.05)
    point_lights.append((-4.4, 3.8, 44.0, 1.8, 0.95, 0.42, 18.0, "riverbank"))
    point_lights.append((+4.4, 3.8, 37.2, 1.8, 0.95, 0.42, 18.0, "riverbank"))

    # 6 Massive Ancient Gnarled Oaks framing the riverbank & river vistas
    for ox, oz, sc, sd in [
        (-8.8, 49.5, 1.15, 11), (+9.2, 47.0, 1.25, 12),
        (-13.5, 40.5, 1.35, 13), (+12.8, 39.2, 1.20, 14),
        (-22.0, 48.0, 1.50, 15), (+24.0, 50.0, 1.45, 16),
    ]:
        add_ancient_oak(mb, ox, 0.0, oz, scale=sc, seed=sd)
    # Lush rose & ivy bushes lining riverbank path
    rng = np.random.default_rng(88)
    for lx in (-5.6, 5.6):
        for lz in np.linspace(38.5, 53.5, 6):
            for _ in range(3):
                mb.add_bent_foliage_card("rose_bush", lx + rng.uniform(-0.8, 0.8), 1.15, lz + rng.uniform(-0.8, 0.8),
                                         2.2, rng.uniform(0, 6.28), rng.uniform(-0.2, 0.3), bend=0.28)

    # =========================================================================
    # ZONE 2: MASSIVE GOTHIC STONE BRIDGE (z = +36 .. +16, arched y = 0 .. 1.15)
    # =========================================================================
    n_bseg = 16
    for i in range(n_bseg):
        z0 = 16.0 + (20.0 * i) / n_bseg
        z1 = 16.0 + (20.0 * (i + 1)) / n_bseg
        zm = 0.5 * (z0 + z1)
        ym = ground_height(0.0, zm, 0)
        # Bridge deck roadway slab (top right at ym)
        mb.add_box("bridge_cobble", 0.0, ym - 0.35, zm, 9.4, 0.70, (20.0 / n_bseg) + 0.12, uv_scale=0.35)
        # Heavy molded stone bridge side spandrel beam
        for sx in (-4.85, 4.85):
            mb.add_box("gothic_stone", sx, ym - 0.65, zm, 0.65, 1.45, (20.0 / n_bseg) + 0.12, uv_scale=0.25)
    # Bridge balustrades following the arch curve
    for sx in (-4.85, 4.85):
        for i in range(4):
            z0 = 16.0 + i * 5.0; z1 = z0 + 5.0
            add_balustrade_run(mb, sx, z0, sx, z1, ground_height(sx, z0), ground_height(sx, z1), height=1.32, spacing=1.25)
    # Monumental bridge piers descending deep into the misty river + pointed Gothic under-arches!
    for pz in (34.8, 26.0, 17.2):
        for sx in (-5.0, 5.0):
            mb.add_box("gothic_stone", sx, -2.0, pz, 1.65, 6.2, 2.2, uv_scale=0.18)
            add_gothic_lantern(mb, sx, ground_height(sx, pz) + 0.0, pz, flames, scale=1.08)
    for az in (30.4, 21.6):
        mb.add_gothic_arch("gothic_stone", 0.0, -4.4, az, span=7.4, pillar_h=1.2, arch_h=3.6, depth=9.8, thickness=0.95, rot_y=math.pi*0.5)
    point_lights.append((-5.0, 4.8, 26.0, 2.0, 1.05, 0.45, 22.0, "bridge"))
    point_lights.append((+5.0, 4.8, 26.0, 2.0, 1.05, 0.45, 22.0, "bridge"))

    # =========================================================================
    # ZONE 3: LUXURIOUS PALACE COURTYARD, FOUNTAIN, BENCH & ROSE GARDEN (z = +16 .. -14)
    # =========================================================================
    # Grand obsidian & gold marble courtyard plaza (y = 0.0)
    mb.add_box("courtyard_marble", 0.0, -0.35, 3.5, 56.0, 0.70, 26.5, uv_scale=0.14)
    # North river retaining cliff wall beneath courtyard edge (z = 16.5)
    mb.add_box("gothic_stone", 0.0, -3.5, 16.8, 180.0, 7.0, 2.5, uv_scale=0.12)
    # Misty dark valley plateau extending East & North beneath palace cliffs
    mb.add_box("gothic_stone", 110.0, -4.5, -55.0, 175.0, 6.0, 145.0, uv_scale=0.05)
    mb.add_box("gothic_stone", -110.0, -4.5, -55.0, 175.0, 6.0, 145.0, uv_scale=0.05)
    # Flanking courtyard balustrades overlooking the misty river gorge
    add_balustrade_run(mb, -27.5, 16.2, -5.2, 16.2, 0.0, 0.0, height=1.40, spacing=1.45)
    add_balustrade_run(mb, +5.2, 16.2, +27.5, 16.2, 0.0, 0.0, height=1.40, spacing=1.45)
    add_balustrade_run(mb, -27.5, 16.2, -27.5, -14.0, 0.0, 0.0, height=1.40, spacing=1.55)
    add_balustrade_run(mb, +27.5, 16.2, +27.5, -14.0, 0.0, 0.0, height=1.40, spacing=1.55)

    # Centerpiece Sculpted Baroque Fountain at (0, 0, +2.0)
    add_ornate_fountain(mb, *FOUNTAIN_POS)

    # Carved Gothic Stone Bench at (+7.4, 0, +5.2) + symmetrical companion bench on West side
    add_stone_bench(mb, *BENCH_POS, yaw=BENCH_YAW)
    add_stone_bench(mb, -7.4, 0.0, 5.2, yaw=+2.35)

    # Luxurious Courtyard Rose Gardens (low carved stone planters + dense blooming crimson rose bushes!)
    for rx, rz in [(11.5, 7.5), (11.5, -1.5), (-11.5, 7.5), (-11.5, -1.5), (17.5, 4.0), (-17.5, 4.0)]:
        mb.add_box("gothic_stone", rx, 0.26, rz, 5.4, 0.52, 4.2, uv_scale=0.35)
        for _ in range(9):
            mb.add_bent_foliage_card(
                "rose_bush",
                rx + rng.uniform(-2.1, 2.1), 1.25 + rng.uniform(-0.2, 0.45), rz + rng.uniform(-1.5, 1.5),
                rng.uniform(2.0, 2.7), rng.uniform(0, 6.28), rng.uniform(-0.25, 0.3), bend=0.30
            )
    # Courtyard ancient oaks framing outer corners of the estate
    add_ancient_oak(mb, -24.5, 0.0, 11.5, scale=1.18, seed=21)
    add_ancient_oak(mb, +24.5, 0.0, 11.5, scale=1.22, seed=22)

    # Courtyard Gothic Lanterns
    for lx, lz in [(-9.0, 13.5), (+9.0, 13.5), (-15.5, 2.0), (+15.5, 2.0), (-7.5, -6.8), (+7.5, -6.8)]:
        add_gothic_lantern(mb, lx, 0.0, lz, flames, scale=1.12)
    point_lights.append((0.0, 5.5, 2.0, 1.2, 0.85, 0.70, 22.0, "courtyard"))
    point_lights.append((+7.5, 4.2, -6.8, 1.9, 1.05, 0.48, 22.0, "courtyard"))
    point_lights.append((-7.5, 4.2, -6.8, 1.9, 1.05, 0.48, 22.0, "courtyard"))

    # Monumental Marble Grand Staircase rising from courtyard (z=-8, y=0) to Palace Doors (z=-14, y=1.6)
    n_steps = 10
    for s in range(n_steps):
        u0 = s / n_steps; u1 = (s + 1) / n_steps
        zs = -8.0 - 6.0 * (u0 + u1) * 0.5
        yh = 1.6 * u1
        mb.add_box("courtyard_marble", 0.0, yh * 0.5, zs, 13.0 - s * 0.15, yh, 6.0 / n_steps + 0.06, uv_scale=0.25)
    # Flanking sculpted staircase cheek walls with gold rail trim
    for sx in (-6.7, 6.7):
        mb.add_box("gothic_stone", sx, 1.15, -11.0, 0.9, 2.3, 6.6, uv_scale=0.28)
        mb.add_box("gold_filigree", sx, 2.34, -11.0, 0.96, 0.08, 6.7, uv_scale=0.4)
    # Grand crimson velvet stair carpet runner leading right into the palace!
    for s in range(n_steps):
        u0 = s / n_steps; u1 = (s + 1) / n_steps
        zs = -8.0 - 6.0 * (u0 + u1) * 0.5
        yh = 1.6 * u1
        mb.add_box("velvet_carpet", 0.0, yh + 0.025, zs, 4.6, 0.04, 6.0 / n_steps + 0.08, uv_scale=0.20)

    # =========================================================================
    # IMPOSSIBLY ENORMOUS PALACE GRAND FACADE, COLOSSAL TOWERS & FLYING BUTTRESSES
    # =========================================================================
    # Main Grand Entrance Portal (z = -14.2) framing the animated Double Palace Doors
    mb.add_gothic_arch("gothic_stone", 0.0, 1.6, -14.2, span=4.8, pillar_h=5.2, arch_h=3.2, depth=2.0, thickness=1.15)
    mb.add_gothic_arch("gold_filigree", 0.0, 1.6, -13.15, span=5.0, pillar_h=5.2, arch_h=3.35, depth=0.25, thickness=0.22)
    # Flanking Entrance Columns & Facade Wall (leaving open door bay x=-2.4..+2.4, y=1.6..8.4, and upper balcony opening!)
    for sx in (-3.6, 3.6, -9.8, 9.8, -16.5, 16.5):
        add_fluted_column(mb, sx, 1.6, -13.4, height=16.8, radius=0.72)
    # Lower palace facade wings flanking the grand door
    mb.add_box("palace_facade", -14.5, 10.2, -14.6, 24.2, 17.6, 1.2, uv_scale=0.09)
    mb.add_box("palace_facade", +14.5, 10.2, -14.6, 24.2, 17.6, 1.2, uv_scale=0.09)
    # Upper facade spandrel & Colossal Illuminated Cathedral Rose Window (above Overlook Balcony, y = 13..25)
    mb.add_box("gothic_stone", 0.0, 10.4, -14.6, 6.2, 3.2, 1.4, uv_scale=0.14)
    mb.add_box("palace_facade", 0.0, 24.5, -14.6, 32.0, 14.0, 1.8, uv_scale=0.075)
    # Giant glowing stained-glass Rose Window centered at (0, 25.5, -13.55)!
    rw_r = 5.8
    rw_v, rw_n, rw_u, rw_t = [(0.0, 25.5, -13.55)], [(0, 0, 1)], [(0.5, 0.5)], []
    for s in range(32):
        a = 2 * math.pi * s / 32.0
        rw_v.append((math.cos(a) * rw_r, 25.5 + math.sin(a) * rw_r, -13.55))
        rw_n.append((0, 0, 1))
        rw_u.append((0.5 + 0.5 * math.cos(a), 0.5 - 0.5 * math.sin(a)))
    for s in range(32):
        rw_t.append((0, 1 + s, 1 + (s + 1) % 32))
    mb.add_mesh("stained_glass_rose", rw_v, rw_n, rw_u, rw_t)
    # Sculpted stone & gold frame ring around Rose Window
    mb.add_lathe("gothic_stone", 0.0, 25.5, -13.6, [(rw_r + 0.7, -0.5), (rw_r + 0.7, 0.4), (rw_r - 0.15, 0.4), (rw_r - 0.15, -0.5)],
                 segs=32, rot_x=math.pi * 0.5)
    mb.add_lathe("gold_filigree", 0.0, 25.5, -13.3, [(rw_r + 0.25, -0.1), (rw_r + 0.25, 0.15), (rw_r - 0.05, 0.15)],
                 segs=32, rot_x=math.pi * 0.5)

    # Colossal FFXIV / Castlevania Multi-Tier Palace Towers & Cathedrals rising 65..130 units into the sunset clouds!
    add_palace_tower(mb, -18.0, 0.0, -11.5, radius=3.8, height=46.0, spire_h=24.0, has_windows=True)
    add_palace_tower(mb, +18.0, 0.0, -11.5, radius=3.8, height=46.0, spire_h=24.0, has_windows=True)
    # Huge outer Palace Wing Towers
    add_palace_tower(mb, -46.5, 0.0, -28.0, radius=6.5, height=58.0, spire_h=30.0, has_windows=True)
    add_palace_tower(mb, +46.5, 0.0, -28.0, radius=6.5, height=58.0, spire_h=30.0, has_windows=True)
    # Impossibly Enormous Central Grand Citadel Keep behind the rooftop (y up to 132!)
    add_palace_tower(mb, 0.0, 0.0, -64.0, radius=13.5, height=82.0, spire_h=46.0, has_windows=True)
    add_palace_tower(mb, -24.0, 0.0, -58.0, radius=8.2, height=68.0, spire_h=36.0, has_windows=True)
    add_palace_tower(mb, +24.0, 0.0, -58.0, radius=8.2, height=68.0, spire_h=36.0, has_windows=True)
    # Massive FFXIII/FFXIV sweeping crystalline-gold ribbed cathedral arches spanning between central keep & twin towers!
    for sx in (-1.0, 1.0):
        pts = [
            (sx * 18.0, 32.0, -12.0),
            (sx * 14.0, 56.0, -38.0),
            (sx * 6.0,  76.0, -55.0),
        ]
        mb.add_curved_tube("gold_filigree", pts, [0.95, 0.72, 0.55], segs=8)
        pts2 = [
            (sx * 44.0, 28.0, -28.0),
            (sx * 24.0, 52.0, -45.0),
            (sx * 12.0, 68.0, -60.0),
        ]
        mb.add_curved_tube("gothic_stone", pts2, [1.45, 1.15, 0.90], segs=8)

    # =========================================================================
    # ZONE 4: GLAMOROUS BAROQUE GRAND FOYER (x = -14..+14, z = -14..-40, y = 1.6)
    # =========================================================================
    # Polished obsidian-gold marble foyer floor & sweeping crimson brocade carpet
    mb.add_box("courtyard_marble", 0.0, 1.30, -27.0, 29.0, 0.60, 27.0, uv_scale=0.16)
    mb.add_box("velvet_carpet", 0.0, 1.62, -26.5, 4.8, 0.03, 25.0, uv_scale=0.18)
    # Side carpet runner leading West into Banquet Dining Hall!
    mb.add_box("velvet_carpet", -14.0, 1.62, -28.0, 22.0, 0.03, 4.4, uv_scale=0.18, rot_y=math.pi*0.5)
    # Rear Foyer Wall (z = -40.5) + East Wall (x = +14.5 below mezzanine)
    mb.add_box("palace_facade", 0.0, 11.2, -40.5, 30.0, 19.6, 1.2, uv_scale=0.10)
    mb.add_box("palace_facade", +14.5, 4.6, -27.0, 1.2, 6.2, 27.0, uv_scale=0.12)
    # Vaulted Foyer Ceiling (y = 18.2 — supports the Rooftop Parapet above!)
    mb.add_box("gothic_stone", 0.0, 18.2, -27.0, 30.0, 0.70, 27.0, uv_scale=0.12)
    # Grand Interior Colonnade & Ribbed Gothic Vault Arches across Foyer Nave!
    for fz in (-18.5, -24.5, -30.5, -36.5):
        add_fluted_column(mb, -10.5, 1.6, fz, height=16.3, radius=0.68)
        add_fluted_column(mb, +10.5, 1.6, fz, height=16.3, radius=0.68)
        mb.add_gothic_arch("gothic_stone", 0.0, 1.6, fz, span=20.2, pillar_h=10.8, arch_h=5.6, depth=1.1, thickness=0.9)
    # Two Opulent Gilded Crystal Chandeliers suspended down Foyer Nave!
    add_chandelier(mb, 0.0, 18.0, -21.5, drop=6.2, radius=2.7, flame_list=flames)
    add_chandelier(mb, 0.0, 18.0, -32.0, drop=6.2, radius=2.7, flame_list=flames)
    point_lights.append((0.0, 11.5, -21.5, 2.4, 1.45, 0.68, 28.0, "foyer"))
    point_lights.append((0.0, 11.5, -32.0, 2.2, 1.35, 0.62, 28.0, "foyer"))
    # Wall candelabras along foyer colonnade
    for sx in (-10.0, +10.0):
        for fz in (-21.5, -27.5, -33.5):
            add_candelabra(mb, sx * 0.88, 1.6, fz, flames, arms=5, scale=1.45)

    # Grand Interior Staircase ascending from Foyer (x=+8, z=-36, y=1.6) to Mezzanine (z=-25, y=7.6)
    n_istep = 18
    for s in range(n_istep):
        u0, u1 = s / n_istep, (s + 1) / n_istep
        zs = -36.0 + 11.0 * (u0 + u1) * 0.5
        yh = 1.6 + 6.0 * u1
        mb.add_box("courtyard_marble", 8.0, 1.6 + (yh - 1.6) * 0.5, zs, 5.2, yh - 1.6, 11.0 / n_istep + 0.06, uv_scale=0.25)
        mb.add_box("velvet_carpet", 8.0, yh + 0.025, zs, 3.0, 0.03, 11.0 / n_istep + 0.08, uv_scale=0.22)

    # =========================================================================
    # ZONE 5: CANDLELIT GRAND BANQUET DINING HALL (x = -38 .. -14, z = -18 .. -40, y = 1.6)
    # =========================================================================
    mb.add_box("courtyard_marble", -26.0, 1.30, -29.0, 25.0, 0.60, 23.0, uv_scale=0.16)
    mb.add_box("velvet_carpet", -21.2, 1.62, -29.0, 4.4, 0.03, 19.0, uv_scale=0.18)
    # Dining Hall Walls (West wall with tall glowing lancets, North/South walls, Vaulted Ceiling)
    mb.add_box("palace_facade", -38.5, 8.6, -29.0, 1.2, 14.5, 23.5, uv_scale=0.10)
    mb.add_box("palace_facade", -26.0, 8.6, -40.5, 25.5, 14.5, 1.2, uv_scale=0.10)
    mb.add_box("palace_facade", -26.0, 8.6, -17.5, 25.5, 14.5, 1.2, uv_scale=0.10)
    mb.add_box("gothic_stone", -26.0, 15.6, -29.0, 25.5, 0.70, 23.5, uv_scale=0.12)
    # Triple Gothic Archway dividing Foyer & Dining Hall at x = -14.0
    for dz in (-22.0, -29.0, -36.0):
        add_fluted_column(mb, -14.0, 1.6, dz - 3.0, height=13.8, radius=0.58)
        mb.add_gothic_arch("gothic_stone", -14.0, 1.6, dz, span=5.6, pillar_h=8.2, arch_h=3.6, depth=1.1, thickness=0.75, rot_y=math.pi*0.5)
    # Dining Hall Chandeliers
    add_chandelier(mb, -26.5, 15.4, -25.0, drop=4.8, radius=2.3, flame_list=flames)
    add_chandelier(mb, -26.5, 15.4, -33.5, drop=4.8, radius=2.3, flame_list=flames)
    point_lights.append((-24.5, 7.2, -28.0, 2.5, 1.38, 0.56, 24.0, "dining"))
    point_lights.append((-26.5, 4.4, -28.5, 2.2, 1.12, 0.40, 14.0, "dining"))  # warm candle glow on Meiko!

    # LONG BANQUET DINING TABLE (center x=-26.5, z=-29.5, length=14, width=2.8, tabletop y=1.6+1.22=2.82)
    tx, ty_fl, tz = DINING_TABLE_POS
    tab_y = ty_fl + 1.22
    mb.add_box("carved_wood_door", tx, tab_y - 0.08, tz, 2.8, 0.16, 14.4, uv_scale=0.35)
    mb.add_box("velvet_carpet", tx, tab_y + 0.015, tz, 1.75, 0.02, 14.2, uv_scale=0.28)
    # Carved wooden table trestle legs
    for lz in (-5.5, -1.8, +1.8, +5.5):
        mb.add_lathe("carved_wood_door", tx - 0.95, ty_fl, tz + lz, [(0.24, 0.0), (0.14, 0.35), (0.20, 0.72), (0.12, 1.15)], segs=10)
        mb.add_lathe("carved_wood_door", tx + 0.95, ty_fl, tz + lz, [(0.24, 0.0), (0.14, 0.35), (0.20, 0.72), (0.12, 1.15)], segs=10)
    # Ornate High-Back Gothic Dining Chairs along West side (leaving East side clear for Meiko!)
    for cz in np.linspace(tz - 5.4, tz + 5.4, 6):
        cx_ch = tx - 2.15
        mb.add_box("carved_wood_door", cx_ch, ty_fl + 0.76, cz, 0.92, 0.10, 0.88, uv_scale=0.5)
        mb.add_box("velvet_curtain", cx_ch, ty_fl + 0.83, cz, 0.78, 0.06, 0.76, uv_scale=0.5)
        mb.add_box("carved_wood_door", cx_ch - 0.42, ty_fl + 1.55, cz, 0.10, 1.55, 0.86, uv_scale=0.5)
        mb.add_box("velvet_curtain", cx_ch - 0.35, ty_fl + 1.55, cz, 0.06, 1.15, 0.62, uv_scale=0.5)
        for lx in (-0.38, 0.38):
            for lz2 in (-0.36, 0.36):
                mb.add_box("carved_wood_door", cx_ch + lx, ty_fl + 0.38, cz + lz2, 0.08, 0.76, 0.08)

    # Tabletop Banquet Props: Tall Gilded Candelabras, Silver Platters, Extra Goblets & Wine Bottles!
    for cz in (tz - 5.0, tz - 1.2, tz + 2.8, tz + 5.6):
        add_candelabra(mb, tx - 0.15, tab_y, cz, flames, arms=5, scale=0.95)
    # Extra static tableware (silver platters, goblets, wine bottles along table)
    for cz in np.linspace(tz - 5.6, tz + 5.6, 8):
        # Silver/gold charger plate
        mb.add_lathe("gold_filigree", tx - 0.85, tab_y + 0.01, cz, [(0.02, 0.0), (0.30, 0.01), (0.36, 0.05)], segs=14)
        mb.add_lathe("gold_filigree", tx + 0.85, tab_y + 0.01, cz, [(0.02, 0.0), (0.30, 0.01), (0.36, 0.05)], segs=14)
        # Goblet beside plate (skip Meiko's interactive wine pickup spot near z=-28.0!)
        if abs(cz - WINE_PICKUP_POS[2]) > 1.2:
            mb.add_lathe("gold_filigree", tx + 0.55, tab_y + 0.01, cz + 0.32,
                         [(0.05, 0.0), (0.015, 0.14), (0.065, 0.28), (0.055, 0.34)], segs=10)
            if int(round(cz)) % 2 == 0:
                mb.add_lathe("wine_bottle", tx - 0.45, tab_y + 0.01, cz - 0.25,
                             [(0.065, 0.0), (0.068, 0.24), (0.024, 0.36), (0.024, 0.48)], segs=10)

    # =========================================================================
    # ZONE 6: UPPER MEZZANINE CATHEDRAL WINDOW & VELVET CURTAINS GALLERY (y = 7.6)
    # =========================================================================
    # Elevated East Mezzanine Wing floor (x = +4.5 .. +23.2, z = -14 .. -32, y = 7.6)
    mb.add_box("courtyard_marble", 13.8, 7.30, -23.0, 19.2, 0.60, 19.0, uv_scale=0.16)
    mb.add_box("velvet_carpet", 14.5, 7.62, -22.5, 14.0, 0.03, 4.6, uv_scale=0.20, rot_y=math.pi*0.5)
    # Ceiling & North/South enclosure walls of East Mezzanine Gallery
    mb.add_box("gothic_stone", 13.8, 17.8, -23.0, 19.5, 0.60, 19.5, uv_scale=0.12)
    mb.add_box("palace_facade", 13.8, 12.6, -32.5, 19.5, 10.6, 1.0, uv_scale=0.12)
    # Tall Open Cathedral Sunset Window Wall at x = +22.8 (open center bay z = -25.8 .. -19.2 for blazing sunset!)
    mb.add_box("gothic_stone", 22.8, 12.6, -29.2, 1.1, 10.6, 6.8, uv_scale=0.14)
    mb.add_box("gothic_stone", 22.8, 12.6, -16.4, 1.1, 10.6, 5.6, uv_scale=0.14)
    # Sculpted Gothic pointed window arch & slender stone mullions framing the blazing sunset sky!
    mb.add_gothic_arch("gothic_stone", 22.8, 7.6, -22.5, span=6.4, pillar_h=6.2, arch_h=3.6, depth=1.3, thickness=0.65, rot_y=math.pi*0.5)
    for mz in (-24.1, -22.5, -20.9):
        mb.add_box("gothic_stone", 22.8, 12.6, mz, 0.22, 9.4, 0.16, uv_scale=0.4)
    for my in (10.5, 13.4):
        mb.add_box("gothic_stone", 22.8, my, -22.5, 0.20, 0.16, 6.4, uv_scale=0.4)
    # Ornate gilded curtain rod mounted above cathedral window (where animated velvet curtains hang!)
    mb.add_curved_tube("gold_filigree", [(21.7, 15.35, -26.2), (21.7, 15.35, -18.8)], [0.09, 0.09], segs=10)
    for cz in (-26.2, -18.8):
        mb.add_lathe("gold_filigree", 21.7, 15.35, cz, [(0.16, -0.15), (0.20, 0.0), (0.04, 0.35)], segs=10, rot_x=math.pi*0.5)
    # Mezzanine candelabras & warm fill
    add_candelabra(mb, 18.2, 7.6, -26.5, flames, arms=5, scale=1.25)
    add_candelabra(mb, 18.2, 7.6, -18.5, flames, arms=5, scale=1.25)
    point_lights.append((18.5, 11.5, -22.5, 2.6, 1.35, 0.55, 22.0, "mezzanine"))

    # =========================================================================
    # ZONE 7: GRAND OVERLOOK BALCONY TERRACE (x = -8..+8, z = -14..-6.2, y = 7.6)
    # =========================================================================
    mb.add_box("courtyard_marble", 0.0, 7.30, -10.2, 16.4, 0.62, 8.2, uv_scale=0.18)
    # Sculpted stone corbels supporting the overhanging balcony
    for bx in (-6.5, -3.2, 3.2, 6.5):
        mb.add_box("gothic_stone", bx, 6.45, -9.8, 0.85, 1.25, 7.4, uv_scale=0.25)
    # Balcony Gothic stone balustrades overlooking the courtyard & valley
    add_balustrade_run(mb, -8.0, -6.2, +8.0, -6.2, 7.6, 7.6, height=1.32, spacing=1.35)
    add_balustrade_run(mb, -8.0, -14.0, -8.0, -6.2, 7.6, 7.6, height=1.32, spacing=1.35)
    add_balustrade_run(mb, +8.0, -14.0, +8.0, -6.2, 7.6, 7.6, height=1.32, spacing=1.35)
    # Burning bronze Gothic braziers at balcony corners
    add_gothic_lantern(mb, -7.8, 7.6, -6.4, flames, scale=1.02)
    add_gothic_lantern(mb, +7.8, 7.6, -6.4, flames, scale=1.02)
    point_lights.append((-7.8, 11.2, -6.4, 2.1, 1.08, 0.46, 20.0, "balcony"))
    point_lights.append((+7.8, 11.2, -6.4, 2.1, 1.08, 0.46, 20.0, "balcony"))

    # =========================================================================
    # ZONE 8: HIGH PALACE ROOFLINE & SPIRE PARAPET (x = -12..+12, z = -20..-44, y = 18.5)
    # =========================================================================
    mb.add_box("courtyard_marble", 0.0, 18.30, -32.0, 24.4, 0.45, 25.0, uv_scale=0.16)
    add_balustrade_run(mb, -12.0, -20.0, +12.0, -20.0, 18.5, 18.5, height=1.35, spacing=1.45)
    add_balustrade_run(mb, -12.0, -20.0, -12.0, -44.0, 18.5, 18.5, height=1.35, spacing=1.45)
    add_balustrade_run(mb, +12.0, -20.0, +12.0, -44.0, 18.5, 18.5, height=1.35, spacing=1.45)
    # Dramatic Gothic flying buttresses & pinnacle arches lining the palace roofline!
    for rz in (-23.0, -31.0, -39.0):
        for sx in (-1.0, 1.0):
            add_fluted_column(mb, sx * 12.6, 18.5, rz, height=11.5, radius=0.65)
            mb.add_lathe("gothic_stone", sx * 12.6, 30.0, rz, [(0.82, 0.0), (0.65, 2.5), (0.04, 8.8)], segs=8)
            add_gothic_lantern(mb, sx * 11.2, 18.5, rz, flames, scale=1.05)
    point_lights.append((-11.2, 22.0, -31.0, 2.0, 1.0, 0.48, 24.0, "roof"))
    point_lights.append((+11.2, 22.0, -31.0, 2.0, 1.0, 0.48, 24.0, "roof"))

    # =========================================================================
    # DISTANT UNVISITED LANDMARKS (Cathedrals, Aqueduct, Cliff Spire, Jagged Mountains)
    # =========================================================================
    # 1. Distant Twin-Spire Cathedral Citadel on West-North cliff
    add_palace_tower(mb, -108.0, 4.0, -118.0, radius=11.5, height=62.0, spire_h=38.0, has_windows=True)
    add_palace_tower(mb, -88.0, 4.0, -126.0, radius=8.5, height=48.0, spire_h=28.0, has_windows=True)
    mb.add_box("palace_facade", -98.0, 22.0, -122.0, 28.0, 36.0, 18.0, uv_scale=0.06)

    # 2. Distant Grand Cathedral Fortress on East-South cliff (silhouetted directly against the setting sun!)
    add_palace_tower(mb, +115.0, 2.0, -48.0, radius=11.0, height=58.0, spire_h=38.0, has_windows=True)
    add_palace_tower(mb, +126.0, 2.0, -6.0, radius=8.5, height=46.0, spire_h=28.0, has_windows=True)
    mb.add_box("palace_facade", +118.0, 18.0, -32.0, 24.0, 30.0, 22.0, uv_scale=0.06)

    # 3. Distant Monumental Gothic Aqueduct spanning the western misty valley (x = -76, z = +10 .. +88)
    for k in range(6):
        az = 16.0 + k * 12.5
        mb.add_box("gothic_stone", -76.0, 5.0, az - 6.25, 4.2, 26.0, 3.2, uv_scale=0.10)
        mb.add_gothic_arch("gothic_stone", -76.0, -5.0, az, span=9.6, pillar_h=14.0, arch_h=6.5, depth=4.0, thickness=1.5, rot_y=math.pi*0.5)
    mb.add_box("gothic_stone", -76.0, 17.5, 48.0, 4.6, 2.2, 82.0, uv_scale=0.10)

    # 4. Distant Solitary Gothic Watchtower Spire on South-West Ridge
    add_palace_tower(mb, -95.0, 10.0, +115.0, radius=6.2, height=42.0, spire_h=26.0, has_windows=True)
    add_palace_tower(mb, +130.0, 8.0, -88.0, radius=8.5, height=52.0, spire_h=34.0, has_windows=True)

    # 5. Jagged Dark-Fantasy Horizon Mountain Ring (r = 210..310) framing the valley & sunset horizon!
    m_verts, m_norms, m_uvs, m_tris = [], [], [], []
    n_az = 72
    rng_m = np.random.default_rng(777)
    for i in range(n_az + 1):
        a = 2.0 * math.pi * (i % n_az) / n_az
        # Dramatic craggy silhouettes, slightly lower right in the sun-set saddle (+X/+Z, a~0.75) so sun glows cleanly!
        sun_dip = 1.0 - 0.58 * math.exp(-((a - 1.52) ** 2) / 0.14)
        h = (32.0 + 26.0 * math.sin(a * 5.0) ** 2 + 18.0 * math.cos(a * 11.0 + 1.2) ** 2) * sun_dip
        r_peak = 255.0 + 25.0 * math.sin(a * 7.0)
        r_base = 175.0
        # Base inner skirt, jagged peak crest, outer drop
        m_verts.append((math.sin(a) * r_base, -8.0, math.cos(a) * r_base))
        m_verts.append((math.sin(a) * r_peak, h, math.cos(a) * r_peak))
        m_norms.append((-math.sin(a) * 0.6, 0.8, -math.cos(a) * 0.6))
        m_norms.append((-math.sin(a) * 0.5, 0.86, -math.cos(a) * 0.5))
        m_uvs.append((i * 0.25, 1.0)); m_uvs.append((i * 0.25, 0.0))
    for i in range(n_az):
        i0, i1 = i * 2, i * 2 + 1; i2, i3 = (i + 1) * 2, (i + 1) * 2 + 1
        m_tris.extend([(i0, i2, i1), (i1, i2, i3)])
    mb.add_mesh("distant_mountain", m_verts, m_norms, m_uvs, m_tris)

    world_data = {
        "static_meshes": mb.finalize(),
        "dynamic_props": build_dynamic_props(),
        "flames": np.array(flames, dtype=np.float32),
        "point_lights": point_lights,
    }
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    with open(CACHE_PATH, "wb") as f:
        pickle.dump(world_data, f, protocol=4)

    tot_t = sum(len(v["tris"]) for v in world_data["static_meshes"].values())
    tot_v = sum(len(v["pos"]) for v in world_data["static_meshes"].values())
    print(f"Built Dark Serenity world -> {CACHE_PATH}: {len(world_data['static_meshes'])} material buckets, {tot_v} verts, {tot_t} tris, {len(flames)} candle/lantern flames, {len(point_lights)} dynamic lights")
    return world_data

if __name__ == "__main__":
    build_world(force=True)
