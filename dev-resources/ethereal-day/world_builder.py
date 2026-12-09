"""
High-poly AAA 3D open-world stage & cityscape builder for "Ethereal Day"
(Ultimate Idol: Mega Star Pro — MBSE).

Fuses:
- Mirror's Edge pure-white ceramic & reflective cyan glass skyscrapers + skybridges
- Dragon Ball streamlined capsule domes & curved maglev sky-arches
- Phantasy Star Online 2 (PSO2) luminous photonic rings, energy pylons & celestial astrolabe plaza
- Final Fantasy XIII / XIV x Disney Pink Crystal Palace in the distance
- Sculpted organic 3D trees with curved 3D-volumetric 2D leaf & sakura blossom sprite cards

Also exports `get_stage_height(x, z)` so character IK feet match stairs & terraces precisely.
"""
import math
import numpy as np


def get_stage_height(x, z):
    """Exact ground elevation across all 4 walkable stage zones (meters)."""
    # Zone D: Royal Vista Overlook & Grand Marble Staircase (z > 9.5)
    if z >= 13.5 and abs(x) <= 9.5:
        return 0.90
    if 9.5 < z < 13.5 and abs(x) <= 6.2:
        # Smoothly ramped over the 6 marble steps (each riser 0.15m)
        t = (z - 9.5) / 4.0
        return 0.90 * t
    # Zone C: Crystal Garden Terrace (x > 9.5, z in [-7.5, 9.0])
    if x >= 11.5 and -7.5 <= z <= 9.0:
        return 0.36
    if 9.5 < x < 11.5 and -5.5 <= z <= 6.5:
        t = (x - 9.5) / 2.0
        return 0.36 * t
    return 0.0


class MeshBuilder:
    """Accumulates clean indexed geometry (pos, nrm, uv) grouped by material ID."""

    def __init__(self):
        self.batches = {}

    def _batch(self, mat):
        if mat not in self.batches:
            self.batches[mat] = {'pos': [], 'nrm': [], 'uv': [], 'idx': [], 'vcount': 0}
        return self.batches[mat]

    def add_mesh(self, mat, pos, nrm, uv, idx):
        b = self._batch(mat)
        base = b['vcount']
        pos = np.asarray(pos, dtype=np.float32)
        nrm = np.asarray(nrm, dtype=np.float32)
        uv = np.asarray(uv, dtype=np.float32)
        idx = np.asarray(idx, dtype=np.uint32) + base
        b['pos'].append(pos)
        b['nrm'].append(nrm)
        b['uv'].append(uv)
        b['idx'].append(idx)
        b['vcount'] += len(pos)

    def add_box(self, mat, center, size, rot_y=0.0, uv_scale=0.25, bevel=0.0):
        """Crisp architectural box (optionally top-chamfered if bevel>0) with world-scaled UVs."""
        cx, cy, cz = center
        sx, sy, sz = size
        hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
        c, s = math.cos(rot_y), math.sin(rot_y)

        def xf(p):
            x, y, z = p
            return (cx + x * c + z * s, cy + y, cz - x * s + z * c)

        def xfn(n):
            x, y, z = n
            return (x * c + z * s, y, -x * s + z * c)

        bx = max(0.0, min(bevel, hx * 0.45))
        bz = max(0.0, min(bevel, hz * 0.45))
        tx, tz = hx - bx, hz - bz

        # 6 faces with proper outward normals & tileable world-scale UVs
        faces = [
            # +Z front
            ([(-hx, -hy, hz), (hx, -hy, hz), (tx, hy, tz), (-tx, hy, tz)], (0, 0, 1), (sx, sy)),
            # -Z back
            ([(hx, -hy, -hz), (-hx, -hy, -hz), (-tx, hy, -tz), (tx, hy, -tz)], (0, 0, -1), (sx, sy)),
            # +X right
            ([(hx, -hy, hz), (hx, -hy, -hz), (tx, hy, -tz), (tx, hy, tz)], (1, 0, 0), (sz, sy)),
            # -X left
            ([(-hx, -hy, -hz), (-hx, -hy, hz), (-tx, hy, tz), (-tx, hy, -tz)], (-1, 0, 0), (sz, sy)),
            # +Y top
            ([(-tx, hy, tz), (tx, hy, tz), (tx, hy, -tz), (-tx, hy, -tz)], (0, 1, 0), (sx, sz)),
            # -Y bottom
            ([(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)], (0, -1, 0), (sx, sz)),
        ]
        pos, nrm, uv, idx = [], [], [], []
        for fi, (pts, n, (wu, wv)) in enumerate(faces):
            base = fi * 4
            # Compute face normal cleanly if chamfered
            p0, p1, p2, p3 = [np.array(xf(p), dtype=np.float32) for p in pts]
            fn = np.cross(p1 - p0, p2 - p0)
            fn_len = np.linalg.norm(fn)
            fn = fn / fn_len if fn_len > 1e-6 else np.array(xfn(n), dtype=np.float32)
            pos.extend([p0, p1, p2, p3])
            nrm.extend([fn, fn, fn, fn])
            u_max = wu * uv_scale
            v_max = wv * uv_scale
            uv.extend([(0, v_max), (u_max, v_max), (u_max, 0), (0, 0)])
            idx.extend([(base, base + 1, base + 2), (base, base + 2, base + 3)])
        self.add_mesh(mat, pos, nrm, uv, idx)

    def add_cylinder(self, mat, base_center, r_bot, r_top, height, segs=24, cap_top=True, cap_bot=False, uv_rep_u=2.0, uv_rep_v=1.0, rot_y=0.0):
        """Smooth cylinder / tapered turret / spire cone with clean UVs."""
        bx, by, bz = base_center
        pos, nrm, uv, idx = [], [], [], []
        slope = (r_bot - r_top) / max(height, 1e-5)

        for i in range(segs + 1):
            t = i / segs
            a = t * 2.0 * math.pi + rot_y
            ca, sa = math.cos(a), math.sin(a)
            nx, ny, nz = ca, slope, sa
            nl = math.sqrt(nx*nx + ny*ny + nz*nz)
            nx, ny, nz = nx/nl, ny/nl, nz/nl
            pos.append((bx + ca * r_bot, by, bz + sa * r_bot))
            nrm.append((nx, ny, nz))
            uv.append((t * uv_rep_u, uv_rep_v))
            pos.append((bx + ca * r_top, by + height, bz + sa * r_top))
            nrm.append((nx, ny, nz))
            uv.append((t * uv_rep_u, 0.0))

        for i in range(segs):
            k = i * 2
            idx.append((k, k + 2, k + 3))
            idx.append((k, k + 3, k + 1))

        if cap_top and r_top > 1e-4:
            c_idx = len(pos)
            pos.append((bx, by + height, bz))
            nrm.append((0, 1, 0))
            uv.append((0.5, 0.5))
            ring_start = len(pos)
            for i in range(segs + 1):
                a = (i / segs) * 2.0 * math.pi + rot_y
                ca, sa = math.cos(a), math.sin(a)
                pos.append((bx + ca * r_top, by + height, bz + sa * r_top))
                nrm.append((0, 1, 0))
                uv.append((0.5 + 0.5 * ca, 0.5 + 0.5 * sa))
            for i in range(segs):
                idx.append((c_idx, ring_start + i + 1, ring_start + i))

        if cap_bot and r_bot > 1e-4:
            c_idx = len(pos)
            pos.append((bx, by, bz))
            nrm.append((0, -1, 0))
            uv.append((0.5, 0.5))
            ring_start = len(pos)
            for i in range(segs + 1):
                a = (i / segs) * 2.0 * math.pi + rot_y
                ca, sa = math.cos(a), math.sin(a)
                pos.append((bx + ca * r_bot, by, bz + sa * r_bot))
                nrm.append((0, -1, 0))
                uv.append((0.5 + 0.5 * ca, 0.5 + 0.5 * sa))
            for i in range(segs):
                idx.append((c_idx, ring_start + i, ring_start + i + 1))

        self.add_mesh(mat, pos, nrm, uv, idx)

    def add_lathe(self, mat, base_center, profile_rh, segs=24, uv_rep_u=2.0):
        """Revolve a list of (radius, height) points into a sculpted dome, concave spire, or chalice tower."""
        bx, by, bz = base_center
        pos, nrm, uv, idx = [], [], [], []
        n_rings = len(profile_rh)
        # Compute arc-length V and profile tangents for smooth normals
        arc = [0.0]
        for j in range(1, n_rings):
            dr = profile_rh[j][0] - profile_rh[j-1][0]
            dh = profile_rh[j][1] - profile_rh[j-1][1]
            arc.append(arc[-1] + math.sqrt(dr*dr + dh*dh))
        total_arc = max(arc[-1], 1e-5)

        for j in range(n_rings):
            r, h = profile_rh[j]
            j0 = max(0, j - 1)
            j1 = min(n_rings - 1, j + 1)
            dr = profile_rh[j1][0] - profile_rh[j0][0]
            dh = profile_rh[j1][1] - profile_rh[j0][1]
            # Outward normal in (r, h) plane is (dh, -dr)
            nr, nh = dh, -dr
            nl = math.sqrt(nr*nr + nh*nh) + 1e-6
            nr, nh = nr / nl, nh / nl
            v_coord = 1.0 - (arc[j] / total_arc)
            for i in range(segs + 1):
                t = i / segs
                a = t * 2.0 * math.pi
                ca, sa = math.cos(a), math.sin(a)
                pos.append((bx + ca * r, by + h, bz + sa * r))
                nrm.append((ca * nr, nh, sa * nr))
                uv.append((t * uv_rep_u, v_coord))

        stride = segs + 1
        for j in range(n_rings - 1):
            for i in range(segs):
                a = j * stride + i
                b = a + 1
                c = (j + 1) * stride + i
                d = c + 1
                idx.append((a, b, d))
                idx.append((a, d, c))
        self.add_mesh(mat, pos, nrm, uv, idx)

    def add_torus_ring(self, mat, center, major_r, minor_r, segs_u=48, segs_v=12, tilt_x=0.0, tilt_z=0.0, rot_y=0.0, arc_rad=2.0*math.pi, start_ang=0.0):
        """Sleek PSO2/FF13 photonic ring or curved architectural arch/monorail."""
        cx, cy, cz = center
        rx, rz, ry = tilt_x, tilt_z, rot_y
        Rx = np.array([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]], dtype=np.float32)
        Ry = np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]], dtype=np.float32)
        Rz = np.array([[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0], [0, 0, 1]], dtype=np.float32)
        R = Ry @ Rz @ Rx

        pos, nrm, uv, idx = [], [], [], []
        for i in range(segs_u + 1):
            tu = i / segs_u
            u = start_ang + tu * arc_rad
            cu, su = math.cos(u), math.sin(u)
            for j in range(segs_v + 1):
                tv = j / segs_v
                v = tv * 2.0 * math.pi
                cv, sv = math.cos(v), math.sin(v)
                r = major_r + minor_r * cv
                lp = np.array([r * cu, minor_r * sv, r * su], dtype=np.float32)
                ln = np.array([cv * cu, sv, cv * su], dtype=np.float32)
                wp = R @ lp + np.array([cx, cy, cz], dtype=np.float32)
                wn = R @ ln
                pos.append(wp)
                nrm.append(wn)
                uv.append((tu * 6.0, tv))

        stride = segs_v + 1
        for i in range(segs_u):
            for j in range(segs_v):
                a = i * stride + j
                b = (i + 1) * stride + j
                c = b + 1
                d = a + 1
                idx.append((a, b, c))
                idx.append((a, c, d))
        self.add_mesh(mat, pos, nrm, uv, idx)

    def add_tube_path(self, mat, pts, radii, segs=10, uv_v_scale=0.5):
        """Sweeps a smooth circular tube along a 3D spline/polyline (for organic tree branches & sweeping flying buttresses!)."""
        pts = [np.asarray(p, dtype=np.float32) for p in pts]
        n = len(pts)
        pos, nrm, uv, idx = [], [], [], []
        prev_u = None
        v_acc = 0.0

        for k in range(n):
            if k == 0:
                t = pts[1] - pts[0]
            elif k == n - 1:
                t = pts[-1] - pts[-2]
            else:
                t = pts[k + 1] - pts[k - 1]
            tl = float(np.linalg.norm(t))
            t = t / max(tl, 1e-6)
            if k > 0:
                v_acc += float(np.linalg.norm(pts[k] - pts[k - 1])) * uv_v_scale

            if prev_u is None:
                up = np.array([0, 1, 0], dtype=np.float32) if abs(t[1]) < 0.92 else np.array([1, 0, 0], dtype=np.float32)
                u_vec = np.cross(up, t)
                u_vec /= max(float(np.linalg.norm(u_vec)), 1e-6)
            else:
                u_vec = prev_u - np.dot(prev_u, t) * t
                ul = float(np.linalg.norm(u_vec))
                if ul < 1e-5:
                    u_vec = np.cross(np.array([1, 0, 0], dtype=np.float32), t)
                    ul = max(float(np.linalg.norm(u_vec)), 1e-6)
                u_vec /= ul
            prev_u = u_vec
            v_vec = np.cross(t, u_vec)
            rad = radii[k]
            for i in range(segs + 1):
                ang = (i / segs) * 2.0 * math.pi
                ca, sa = math.cos(ang), math.sin(ang)
                dir_r = u_vec * ca + v_vec * sa
                pos.append(pts[k] + dir_r * rad)
                nrm.append(dir_r)
                uv.append((i / segs, v_acc))

        stride = segs + 1
        for k in range(n - 1):
            for i in range(segs):
                a = k * stride + i
                b = a + 1
                c = (k + 1) * stride + i
                d = c + 1
                idx.append((a, c, d))
                idx.append((a, d, b))
        self.add_mesh(mat, pos, nrm, uv, idx)

    def add_curved_leaf_card(self, mat, center, right, up, width, height, bend=0.22):
        """
        3D Volumetric bent 2D foliage/sakura sprite card (3x3 curved grid!).
        Strictly follows MBSE README guideline: leaves use 2D sprites with real 3D bent volume!
        """
        center = np.asarray(center, dtype=np.float32)
        right = np.asarray(right, dtype=np.float32)
        right /= max(float(np.linalg.norm(right)), 1e-6)
        up = np.asarray(up, dtype=np.float32)
        up = up - np.dot(up, right) * right
        up /= max(float(np.linalg.norm(up)), 1e-6)
        fwd = np.cross(right, up)

        pos, nrm, uv, idx = [], [], [], []
        grid = 3
        for j in range(grid + 1):
            tv = j / grid  # 0 bottom -> 1 top
            for i in range(grid + 1):
                tu = i / grid  # 0 left -> 1 right
                lu = (tu - 0.5) * width
                lv = (tv - 0.5) * height
                # Cupped parabolic 3D bend along both axes for true volumetric silhouette!
                cup = -bend * ((tu - 0.5) ** 2 + (tv - 0.5) ** 2) * 2.2
                p = center + right * lu + up * lv + fwd * cup
                # Slightly puffed outward normal so sunlight wraps softly across the canopy
                n = fwd + right * ((tu - 0.5) * 0.55) + up * ((tv - 0.5) * 0.55)
                n /= max(float(np.linalg.norm(n)), 1e-6)
                pos.append(p)
                nrm.append(n)
                uv.append((tu, 1.0 - tv))

        stride = grid + 1
        for j in range(grid):
            for i in range(grid):
                a = j * stride + i
                b = a + 1
                c = (j + 1) * stride + i
                d = c + 1
                idx.append((a, b, d))
                idx.append((a, d, c))
        self.add_mesh(mat, pos, nrm, uv, idx)

    def finalize(self):
        """Merge all lists into contiguous float32/uint32 arrays + compute smooth tangents."""
        from xps_loader import compute_tangents
        out = {}
        for mat, b in self.batches.items():
            if b['vcount'] == 0:
                continue
            pos = np.concatenate(b['pos'], axis=0).astype(np.float32)
            nrm = np.concatenate(b['nrm'], axis=0).astype(np.float32)
            uv = np.concatenate(b['uv'], axis=0).astype(np.float32)
            idx = np.concatenate(b['idx'], axis=0).astype(np.uint32)
            tan = compute_tangents(pos, nrm, uv, idx)
            out[mat] = {'pos': pos, 'nrm': nrm, 'tan': tan, 'uv': uv, 'indices': idx}
        return out


def build_tree(mb, base_pos, scale=1.0, seed=1, is_sakura=True):
    """Build an organic multi-branch 3D tree crowned with 3D-bent volumetric 2D leaf/blossom cards."""
    rng = np.random.default_rng(seed)
    bx, by, bz = base_pos
    trunk_h = 3.2 * scale
    lean_x = float(rng.uniform(-0.25, 0.25)) * scale
    lean_z = float(rng.uniform(-0.25, 0.25)) * scale

    # Gently curving tapered trunk
    trunk_pts = [
        (bx, by - 0.05, bz),
        (bx + lean_x * 0.3, by + trunk_h * 0.35, bz + lean_z * 0.3),
        (bx + lean_x * 0.8, by + trunk_h * 0.72, bz + lean_z * 0.7),
        (bx + lean_x, by + trunk_h, bz + lean_z),
    ]
    trunk_r = [0.34 * scale, 0.24 * scale, 0.19 * scale, 0.14 * scale]
    mb.add_tube_path('bark', trunk_pts, trunk_r, segs=10, uv_v_scale=0.6)

    canopy_centers = []
    # 6 sweeping primary boughs + 2 secondary sub-branches each
    top_pt = np.array(trunk_pts[-1], dtype=np.float32)
    for k in range(6):
        ang = (k / 6.0) * 2.0 * math.pi + float(rng.uniform(-0.28, 0.28))
        spread = float(rng.uniform(1.8, 2.7)) * scale
        rise = float(rng.uniform(1.1, 2.0)) * scale
        ca, sa = math.cos(ang), math.sin(ang)
        p0 = top_pt - np.array([0, 0.25 * scale, 0], dtype=np.float32)
        p1 = top_pt + np.array([ca * spread * 0.45, rise * 0.55, sa * spread * 0.45], dtype=np.float32)
        p2 = top_pt + np.array([ca * spread, rise, sa * spread], dtype=np.float32)
        mb.add_tube_path('bark', [p0, p1, p2], [0.12 * scale, 0.08 * scale, 0.04 * scale], segs=7)
        canopy_centers.append((p2, 1.35 * scale))
        canopy_centers.append(((p1 + p2) * 0.5 + np.array([0, 0.35 * scale, 0]), 1.15 * scale))

        # Sub-branch
        ang2 = ang + float(rng.uniform(-0.55, 0.55))
        p3 = p1 + np.array([math.cos(ang2) * spread * 0.6, rise * 0.75, math.sin(ang2) * spread * 0.6], dtype=np.float32)
        mb.add_tube_path('bark', [p1, p3], [0.075 * scale, 0.032 * scale], segs=6)
        canopy_centers.append((p3, 1.25 * scale))

    # High crown center
    canopy_centers.append((top_pt + np.array([0, 2.2 * scale, 0], dtype=np.float32), 1.65 * scale))

    # Populate each bough cluster with crossing 3D-bent volumetric leaf/sakura cards
    foliage_mat = 'sakura_cards' if is_sakura else 'emerald_cards'
    for cc, rad in canopy_centers:
        for _ in range(5):
            off = np.array([
                float(rng.uniform(-0.55, 0.55)) * rad,
                float(rng.uniform(-0.30, 0.48)) * rad,
                float(rng.uniform(-0.55, 0.55)) * rad,
            ], dtype=np.float32)
            # Random 3D tilted orientation so cards interlock volumetrically from all angles
            yaw = float(rng.uniform(0, 2 * math.pi))
            pitch = float(rng.uniform(-0.65, 0.65))
            roll = float(rng.uniform(-0.45, 0.45))
            right = np.array([math.cos(yaw), math.sin(roll) * 0.4, math.sin(yaw)], dtype=np.float32)
            up = np.array([-math.sin(yaw) * math.sin(pitch), math.cos(pitch), math.cos(yaw) * math.sin(pitch)], dtype=np.float32)
            card_sz = float(rng.uniform(1.35, 2.05)) * scale
            mb.add_curved_leaf_card(foliage_mat, cc + off, right, up, card_sz, card_sz * 0.92, bend=0.28 * scale)


def build_pink_crystal_palace(mb, center=(0.0, -6.0, 215.0)):
    """
    Hero distant landmark: Disney fairy-tale multi-turret castle silhouette (in sakura-pink,
    rose-pearl & champagne-gold instead of blue!) fused with Final Fantasy XIII (Eden/Cocoon
    curved flying wings & glowing orbital rings) & Final Fantasy XIV (Crystarium crystal spire).
    """
    px, py, pz = center

    # 1. Grand multi-tiered octagonal pearl-rose citadel foundation & sweeping sky terraces
    mb.add_cylinder('palace_marble', (px, py - 24.0, pz), 72.0, 62.0, 24.0, segs=16, uv_rep_u=8.0, uv_rep_v=1.5)
    mb.add_cylinder('white_ceramic', (px, py, pz), 63.0, 63.0, 2.6, segs=16, uv_rep_u=12.0, uv_rep_v=0.3)
    # Second sculpted terrace level
    mb.add_cylinder('palace_marble', (px, py + 2.6, pz), 46.0, 42.0, 20.0, segs=16, uv_rep_u=6.0, uv_rep_v=1.5)
    mb.add_cylinder('white_ceramic', (px, py + 22.6, pz), 44.0, 44.0, 2.2, segs=16, uv_rep_u=8.0, uv_rep_v=0.3)
    # Glowing pink photonic band wrapping palace plinth
    mb.add_torus_ring('glow_pink', (px, py + 1.8, pz), 63.5, 0.75, segs_u=64, segs_v=8)
    mb.add_torus_ring('glow_gold', (px, py + 23.6, pz), 44.5, 0.65, segs_u=56, segs_v=8)

    # 2. Grand Sculpted Octagonal Cathedral Keep & Tiered Disney-Pink x FF14 Facade (ZERO boxy blocks!)
    mb.add_cylinder('palace_marble', (px, py + 22.0, pz), 36.0, 31.0, 28.0, segs=12, uv_rep_u=5.0, uv_rep_v=1.5)
    mb.add_lathe('palace_roof', (px, py + 49.0, pz), [(33.0, 0.0), (26.0, 9.0), (22.0, 14.0)], segs=12, uv_rep_u=4.0)
    mb.add_cylinder('palace_marble', (px, py + 50.0, pz), 22.5, 18.5, 26.0, segs=12, uv_rep_u=4.0, uv_rep_v=1.5)
    mb.add_torus_ring('glow_gold', (px, py + 49.5, pz), 33.4, 0.65, segs_u=48, segs_v=8)
    mb.add_torus_ring('glow_pink', (px, py + 75.5, pz), 19.2, 0.55, segs_u=40, segs_v=8)
    # Grand Cinderella-inspired front stepped Rose-Gold Cathedral Arch Pavilion facing the city (-Z)
    mb.add_cylinder('palace_marble', (px, py + 22.0, pz - 23.0), 15.0, 13.5, 24.0, segs=10, uv_rep_u=2.5, uv_rep_v=1.2)
    mb.add_lathe('palace_roof', (px, py + 45.5, pz - 23.0), [(15.2, 0.0), (9.5, 11.0), (3.8, 22.0), (0.05, 29.0)], segs=12, uv_rep_u=2.0)
    mb.add_torus_ring('glow_pink', (px, py + 24.0, pz - 36.8), 10.5, 1.05, segs_u=32, segs_v=8, tilt_x=math.pi * 0.5, arc_rad=math.pi, start_ang=0.0)
    mb.add_torus_ring('glow_gold', (px, py + 24.0, pz - 36.4), 12.2, 0.60, segs_u=32, segs_v=8, tilt_x=math.pi * 0.5, arc_rad=math.pi, start_ang=0.0)
    # Rose-window luminous crystal mandala above the grand entrance
    mb.add_torus_ring('glow_gold', (px, py + 39.0, pz - 36.2), 4.6, 0.45, segs_u=24, segs_v=6, tilt_x=math.pi * 0.5)
    mb.add_torus_ring('glow_pink', (px, py + 39.0, pz - 36.4), 3.0, 0.35, segs_u=24, segs_v=6, tilt_x=math.pi * 0.5)

    # Helper to construct a fairy-tale sculpted pink turret with ornate concave crystal spire & gold finial
    def add_fairy_tower(tx, ty, tz, rad, shaft_h, spire_h, is_hero=False):
        # Tapered ornate pearl-rose marble shaft
        mb.add_cylinder('palace_marble', (tx, ty, tz), rad * 1.06, rad, shaft_h, segs=18, uv_rep_u=2.5, uv_rep_v=max(1.0, shaft_h / 18.0))
        # Flared gothic-fantasia crown gallery ring (lathe chalice flare)
        flare_prof = [
            (rad * 1.00, 0.0),
            (rad * 1.24, 2.2),
            (rad * 1.28, 4.8),
            (rad * 1.16, 5.6),
        ]
        mb.add_lathe('white_ceramic', (tx, ty + shaft_h - 1.0, tz), flare_prof, segs=18)
        # Rose-gold trim band around gallery
        mb.add_torus_ring('glow_gold', (tx, ty + shaft_h + 3.6, tz), rad * 1.30, 0.38 if not is_hero else 0.55, segs_u=28, segs_v=8)
        # Curved Disney-style concave pink faceted crystal spire roof!
        spire_y = ty + shaft_h + 4.4
        spire_prof = [
            (rad * 1.32, 0.0),
            (rad * 1.02, spire_h * 0.22),
            (rad * 0.68, spire_h * 0.48),
            (rad * 0.36, spire_h * 0.74),
            (rad * 0.14, spire_h * 0.92),
            (0.02, spire_h),
        ]
        mb.add_lathe('palace_roof', (tx, spire_y, tz), spire_prof, segs=18, uv_rep_u=2.0)
        # Golden-rose needle finial + hovering crystal orb at summit
        mb.add_cylinder('glow_gold', (tx, spire_y + spire_h - 0.5, tz), 0.35, 0.06, 7.5 if is_hero else 4.5, segs=8)
        mb.add_lathe('glow_pink', (tx, spire_y + spire_h + (5.5 if is_hero else 3.2), tz),
                     [(0.02, 0.0), (1.3 if is_hero else 0.85, 1.5), (0.02, 3.0)], segs=12)

    # 3. Colossal Central Hero Spire (soaring to y = py + 168m!)
    add_fairy_tower(px, py + 72.0, pz, rad=9.2, shaft_h=42.0, spire_h=44.0, is_hero=True)

    # 4. Inner Ring of 6 tall asymmetrical fairy-tale Disney x FF14 spires
    inner_towers = [
        (-18.5, 42.0, -10.0, 6.2, 38.0, 34.0),
        ( 18.5, 42.0, -10.0, 6.2, 42.0, 36.0),
        (-24.0, 32.0,   9.0, 5.8, 34.0, 30.0),
        ( 24.0, 32.0,   9.0, 5.8, 36.0, 32.0),
        (-10.5, 52.0, -15.0, 4.6, 32.0, 28.0),
        ( 11.5, 52.0, -15.0, 4.8, 36.0, 30.0),
    ]
    for ox, oy, oz, r, sh, sph in inner_towers:
        add_fairy_tower(px + ox, py + oy, pz + oz, r, sh, sph)

    # 5. Outer Ring of 8 graceful flanking fairy-tale palace turrets creating unmistakable royal castle silhouette
    outer_towers = [
        (-42.0, 12.0, -18.0, 5.4, 34.0, 28.0),
        ( 42.0, 12.0, -18.0, 5.4, 34.0, 28.0),
        (-54.0,  2.0,  -4.0, 4.8, 28.0, 24.0),
        ( 54.0,  2.0,  -4.0, 4.8, 28.0, 24.0),
        (-34.0, 22.0, -24.0, 4.4, 30.0, 26.0),
        ( 34.0, 22.0, -24.0, 4.4, 30.0, 26.0),
        (-46.0, 10.0,  22.0, 5.0, 32.0, 26.0),
        ( 46.0, 10.0,  22.0, 5.0, 32.0, 26.0),
    ]
    for ox, oy, oz, r, sh, sph in outer_towers:
        add_fairy_tower(px + ox, py + oy, pz + oz, r, sh, sph)

    # 6. Final Fantasy XIII / XIV Crystal-Wing Flying Buttresses arching grandly outward from the keep!
    for side in (-1.0, 1.0):
        for k, (h_top, spread_x, z_off) in enumerate([(92.0, 58.0, -6.0), (76.0, 74.0, 4.0), (58.0, 86.0, -14.0)]):
            pts = []
            rads = []
            for s_i in range(11):
                t = s_i / 10.0
                # Graceful catenary wing curve
                x_c = px + side * (10.0 + spread_x * t)
                y_c = py + h_top * (1.0 - t * 0.85) + math.sin(t * math.pi) * 14.0
                z_c = pz + z_off + math.sin(t * math.pi) * (-8.0)
                pts.append((x_c, y_c, z_c))
                rads.append(2.4 * (1.0 - 0.55 * t))
            mb.add_tube_path('white_ceramic', pts, rads, segs=8)
            # Glowing sakura crystal vein running along upper spine of each buttress
            pts_g = [(p[0], p[1] + 1.5, p[2]) for p in pts]
            mb.add_tube_path('glow_pink', pts_g, [r * 0.38 for r in rads], segs=6)

    # 7. Symmetric Flanking FF13/PSO2 Rose-Quartz Crystal Monoliths framing the palace wings!
    for side in (-1.0, 1.0):
        for ox, oy, oz, r_c, h_c in [(68.0, 16.0, -10.0, 5.2, 46.0), (82.0, 28.0, 12.0, 4.4, 38.0), (58.0, 42.0, 24.0, 3.8, 34.0)]:
            mb.add_lathe('palace_roof', (px + side * ox, py + oy, pz + oz),
                         [(0.05, 0.0), (r_c, h_c * 0.32), (r_c * 0.68, h_c * 0.68), (0.05, h_c)], segs=6, uv_rep_u=1.0)

    # Giant ethereal glowing orbital halo rings behind & around the central crystal spire!
    mb.add_torus_ring('glow_pink', (px, py + 96.0, pz), 46.0, 1.05, segs_u=72, segs_v=10, tilt_x=0.38, tilt_z=0.26)
    mb.add_torus_ring('glow_gold', (px, py + 102.0, pz), 58.0, 0.80, segs_u=72, segs_v=10, tilt_x=-0.30, tilt_z=-0.22)
    mb.add_torus_ring('glow_cyan', (px, py + 84.0, pz), 72.0, 0.70, segs_u=80, segs_v=8, tilt_x=0.16, tilt_z=-0.34)


def build_stage_and_city():
    """Construct complete high-poly 3D open-world scenery for Ethereal Day."""
    mb = MeshBuilder()

    # =========================================================================
    # ZONE A: CENTRAL PRISM PLAZA (x,z in [-11.5..11.5], y = 0.0)
    # =========================================================================
    # Main sculpted octagonal white marble plaza deck (2m thick cantilever over lower city!)
    mb.add_cylinder('plaza_marble', (0.0, -2.0, 0.0), 12.6, 12.2, 2.0, segs=16, cap_top=True, cap_bot=True, uv_rep_u=8.0, uv_rep_v=0.4)
    # Recessed lower support rib ring under cantilevered plaza
    mb.add_cylinder('white_ceramic', (0.0, -5.8, 0.0), 8.2, 11.4, 3.8, segs=16, cap_top=False, cap_bot=True, uv_rep_u=6.0, uv_rep_v=0.6)
    mb.add_torus_ring('glow_cyan', (0.0, -0.06, 0.0), 12.25, 0.09, segs_u=64, segs_v=8)
    mb.add_torus_ring('glow_pink', (0.0, -1.95, 0.0), 12.62, 0.11, segs_u=64, segs_v=8)

    # Centerpiece ornate circular Celestial Medallion inlaid flush at y = +0.008 (zero z-fighting!)
    med_r = 6.8
    segs = 48
    m_pos = [(0.0, 0.008, 0.0)]
    m_nrm = [(0.0, 1.0, 0.0)]
    m_uv = [(0.5, 0.5)]
    m_idx = []
    for i in range(segs + 1):
        a = (i / segs) * 2.0 * math.pi
        ca, sa = math.cos(a), math.sin(a)
        m_pos.append((ca * med_r, 0.008, sa * med_r))
        m_nrm.append((0.0, 1.0, 0.0))
        m_uv.append((0.5 + 0.5 * ca, 0.5 + 0.5 * sa))
    for i in range(segs):
        m_idx.append((0, i + 2, i + 1))
    mb.add_mesh('stage_medallion', m_pos, m_nrm, m_uv, m_idx)

    # Flush luminous halo ring bordering the celestial medallion
    mb.add_torus_ring('glow_cyan', (0.0, 0.02, 0.0), 6.88, 0.055, segs_u=64, segs_v=8)

    # 8 Sweeping Sculpted PSO2 Photonic Pylons around Central Plaza perimeter
    # (Skip exact pathways at -Z skywalk, +Z grand stair, +X crystal garden steps!)
    pylon_angles_deg = [-142, -110, -70, -32, 32, 68, 118, 146]
    for deg in pylon_angles_deg:
        ang = math.radians(deg)
        ca, sa = math.cos(ang), math.sin(ang)
        r0 = 11.4
        # Sculpted pedestal base
        mb.add_cylinder('white_ceramic', (ca * r0, 0.0, sa * r0), 0.72, 0.52, 0.95, segs=8)
        mb.add_torus_ring('glow_cyan', (ca * r0, 0.96, sa * r0), 0.54, 0.05, segs_u=16, segs_v=6)
        # Graceful inward-sweeping curved white ceramic blade arch
        pts, rads = [], []
        for s_i in range(9):
            t = s_i / 8.0
            rr = r0 - 1.9 * (t ** 1.6) + 0.35 * math.sin(t * math.pi)
            yy = 0.85 + 6.8 * t
            pts.append((ca * rr, yy, sa * rr))
            rads.append(0.32 * (1.0 - 0.58 * t))
        mb.add_tube_path('white_ceramic', pts, rads, segs=8)
        # Luminous inner cyan photonic edge filament
        pts_in = [(ca * (math.hypot(p[0], p[2]) - 0.24), p[1], sa * (math.hypot(p[0], p[2]) - 0.24)) for p in pts]
        mb.add_tube_path('glow_cyan', pts_in, [0.065] * len(pts_in), segs=6)
        # Floating sakura crystal prism diamond hovering at the tip of every pylon!
        tip = pts[-1]
        mb.add_lathe('glow_pink', (tip[0], tip[1] + 0.35, tip[2]), [(0.01, 0.0), (0.34, 0.55), (0.01, 1.15)], segs=6)

    # Grand translucent elevated PSO2 Energy Halo Ring crowning Central Plaza (y = 9.4m)
    mb.add_torus_ring('glow_cyan', (0.0, 9.6, 0.0), 10.2, 0.10, segs_u=72, segs_v=8)
    mb.add_torus_ring('glow_pink', (0.0, 10.1, 0.0), 10.9, 0.07, segs_u=72, segs_v=8, tilt_x=0.06, tilt_z=-0.04)

    # Shimmering Reflecting Water Pools flanking West side of Central Plaza (x in [-19, -11.6])
    mb.add_box('white_ceramic', (-15.8, -0.55, 0.0), (8.2, 1.1, 16.5), uv_scale=0.25)
    mb.add_box('water', (-15.8, -0.06, 0.0), (7.2, 0.08, 15.4), uv_scale=0.15)
    mb.add_box('white_ceramic', (-19.6, 0.05, 0.0), (0.55, 0.45, 16.5), uv_scale=0.3)
    # Sculpted glowing fountain rings hovering above the west mirror pool
    for fz in (-4.2, 0.0, 4.2):
        mb.add_cylinder('white_ceramic', (-15.8, -0.04, fz), 0.75, 0.45, 0.45, segs=12)
        mb.add_torus_ring('glow_cyan', (-15.8, 0.48, fz), 0.72, 0.06, segs_u=24, segs_v=6)
        mb.add_torus_ring('glow_pink', (-15.8, 1.35, fz), 0.52, 0.045, segs_u=24, segs_v=6, tilt_x=0.35)

    # =========================================================================
    # ZONE B: SKYWALK ARCH PROMENADE (Mirror's Edge x Dragon Ball, z in [-28..-11])
    # =========================================================================
    mb.add_box('plaza_marble', (0.0, -0.75, -19.5), (8.4, 1.5, 17.5), uv_scale=0.18)
    # Sleek Mirror's Edge glowing guide strips along promenade floor
    for sx in (-3.6, -1.6, 1.6, 3.6):
        mb.add_box('glow_cyan' if abs(sx) > 2.5 else 'glow_pink', (sx, 0.015, -19.5), (0.14, 0.03, 16.8), uv_scale=0.5)
    # Translucent glass safety balustrades + chrome handrails along both sides of Skywalk
    for sx in (-4.05, 4.05):
        mb.add_box('glass_rail', (sx, 0.56, -19.5), (0.10, 0.98, 16.8), uv_scale=0.25)
        mb.add_box('white_ceramic', (sx, 1.08, -19.5), (0.18, 0.08, 17.2), uv_scale=0.4)
        for pz_post in range(-27, -11, 3):
            mb.add_box('white_ceramic', (sx, 0.54, float(pz_post)), (0.20, 1.12, 0.22), uv_scale=0.4)
    # 4 Dragon Ball / Capsule-style sweeping pure-white streamlined arches spanning the Skywalk
    for az in (-26.5, -22.0, -17.5, -13.0):
        mb.add_torus_ring('white_ceramic', (0.0, 0.0, az), 4.65, 0.34, segs_u=28, segs_v=10, tilt_x=math.pi * 0.5, arc_rad=math.pi, start_ang=0.0)
        mb.add_torus_ring('glow_cyan', (0.0, 0.0, az), 4.28, 0.07, segs_u=28, segs_v=6, tilt_x=math.pi * 0.5, arc_rad=math.pi, start_ang=0.0)

    # =========================================================================
    # ZONE C: CRYSTAL GARDEN TERRACE (x in [9.5..22.5], z in [-7.5..9.0], y = 0.36)
    # =========================================================================
    # 3 wide marble connecting steps from Central Plaza (x=9.5..11.5)
    for st in range(3):
        sh = (st + 1) * 0.12
        sx_c = 9.83 + st * 0.66
        mb.add_box('plaza_marble', (sx_c, sh * 0.5 - 0.15, 0.5), (0.72, sh + 0.30, 11.6), uv_scale=0.2)
        mb.add_box('glow_cyan', (sx_c - 0.365, sh + 0.008, 0.5), (0.032, 0.025, 11.4), uv_scale=0.5)
    # Terrace main white marble deck at y = 0.36
    mb.add_box('plaza_marble', (17.4, 0.36 - 1.0, 0.8), (11.8, 2.0, 16.8), uv_scale=0.16)
    mb.add_box('glow_pink', (22.7, 0.34, 0.8), (0.12, 0.08, 16.8), uv_scale=0.5)
    # Glass balustrade along east & south outer edges of Crystal Garden
    mb.add_box('glass_rail', (22.5, 0.90, 0.8), (0.10, 1.02, 16.4), uv_scale=0.25)
    mb.add_box('white_ceramic', (22.5, 1.44, 0.8), (0.18, 0.08, 16.6), uv_scale=0.4)
    # Sculpted curved marble planters with reflecting aqua moat channels & glowing crystal flowers
    planter_spots = [(19.5, 0.36, -4.6), (19.8, 0.36, 1.4), (19.2, 0.36, 6.4), (13.4, 0.36, -6.2), (13.8, 0.36, 7.2)]
    for i_p, (px_t, py_t, pz_t) in enumerate(planter_spots):
        mb.add_cylinder('white_ceramic', (px_t, py_t, pz_t), 1.65, 1.45, 0.55, segs=14)
        mb.add_torus_ring('glow_pink' if i_p % 2 == 0 else 'glow_cyan', (px_t, py_t + 0.56, pz_t), 1.46, 0.05, segs_u=24, segs_v=6)
        # Organic 3D multi-branch tree with 3D-bent volumetric 2D sakura / emerald foliage sprite cards!
        build_tree(mb, (px_t, py_t + 0.45, pz_t), scale=1.08 + (i_p % 2) * 0.14, seed=40 + i_p * 17, is_sakura=(i_p % 3 != 1))

    # Additional lush volumetric Sakura & Emerald trees on the West Plaza terrace framing compositions!
    for i_w, (wx, wy, wz, sc, sak) in enumerate([
        (-13.8, 0.0, -7.8, 1.15, True),
        (-13.5, 0.0,  8.6, 1.12, True),
        (-10.2, 0.90, 16.5, 1.05, False),
        ( 10.2, 0.90, 16.5, 1.08, True),
    ]):
        mb.add_cylinder('white_ceramic', (wx, wy - 0.1, wz), 1.5, 1.35, 0.55, segs=12)
        mb.add_torus_ring('glow_cyan', (wx, wy + 0.46, wz), 1.38, 0.045, segs_u=20, segs_v=6)
        build_tree(mb, (wx, wy + 0.38, wz), scale=sc, seed=120 + i_w * 23, is_sakura=sak)

    # =========================================================================
    # ZONE D: ROYAL VISTA OVERLOOK (z in [9.5..26.0], y = 0.90, facing Pink Palace!)
    # =========================================================================
    # Monumental 6-step white marble Grand Staircase (z = 9.5..13.5, y = 0.0..0.90)
    for st in range(6):
        sh = (st + 1) * 0.15
        sz_c = 9.5 + (st + 0.5) * (4.0 / 6.0)
        mb.add_box('plaza_marble', (0.0, sh * 0.5 - 0.25, sz_c), (11.8, sh + 0.50, 0.72), uv_scale=0.18)
        mb.add_box('glow_pink' if st % 2 == 0 else 'glow_cyan', (0.0, sh + 0.008, sz_c - 0.365), (11.4, 0.025, 0.032), uv_scale=0.5)
    # Sculpted curved staircase cheek walls with glowing light fins
    for sx in (-6.15, 6.15):
        mb.add_box('white_ceramic', (sx, 0.65, 11.5), (0.65, 1.45, 4.4), uv_scale=0.25)
        mb.add_box('glow_pink', (sx, 1.40, 11.5), (0.14, 0.06, 4.2), uv_scale=0.5)

    # Grand Royal Vista Semi-Circular Overlook Deck (starts strictly at z = 13.5 -> 6 marble steps 100% open!)
    mb.add_box('plaza_marble', (0.0, 0.90 - 1.1, 17.25), (17.2, 2.2, 7.5), uv_scale=0.16)
    mb.add_cylinder('plaza_marble', (0.0, 0.90 - 2.2, 21.0), 8.6, 8.6, 2.2, segs=32, cap_top=True, cap_bot=True, uv_rep_u=8.0, uv_rep_v=0.4)
    # Inlaid glowing rose-gold vista crescent rings centered on the Overlook dance area (z = 20.5)
    mb.add_torus_ring('glow_pink', (0.0, 0.92, 20.5), 6.4, 0.065, segs_u=48, segs_v=8)
    mb.add_torus_ring('glow_gold', (0.0, 0.92, 20.5), 4.6, 0.050, segs_u=48, segs_v=8)
    # Transparent glass cliffside safety railing curving along the panoramic front edge (z = 21.0..29.4)
    for k in range(18):
        a0 = math.radians(-82 + k * (164.0 / 18.0))
        a1 = math.radians(-82 + (k + 1) * (164.0 / 18.0))
        am = 0.5 * (a0 + a1)
        rr = 8.42
        seg_len = rr * (a1 - a0)
        gx, gz = math.sin(am) * rr, 21.0 + math.cos(am) * rr
        mb.add_box('glass_rail', (gx, 1.44, gz), (seg_len, 0.98, 0.09), rot_y=-am, uv_scale=0.3)
        mb.add_box('white_ceramic', (gx, 1.95, gz), (seg_len + 0.04, 0.08, 0.16), rot_y=-am, uv_scale=0.4)

    # Twin Soaring FF13/PSO2 Wing Arches framing the Pink Crystal Palace view from the Overlook!
    for side in (-1.0, 1.0):
        pts, rads = [], []
        for s_i in range(12):
            t = s_i / 11.0
            ax = side * (8.8 - 3.4 * math.sin(t * math.pi * 0.72) + 1.8 * t)
            ay = 0.90 + 13.5 * (t ** 0.85)
            az = 21.5 + 4.8 * math.sin(t * math.pi * 0.65)
            pts.append((ax, ay, az))
            rads.append(0.58 * (1.0 - 0.68 * t))
        mb.add_tube_path('white_ceramic', pts, rads, segs=10)
        pts_g = [(p[0] - side * 0.35, p[1], p[2]) for p in pts]
        mb.add_tube_path('glow_pink', pts_g, [r * 0.25 for r in rads], segs=6)

    # =========================================================================
    # MID-GROUND CITYSCAPE: MIRROR'S EDGE x DRAGON BALL x PSO2 METROPOLIS
    # Carefully leaves open panoramic corridor along +Z (|x| < 42) so the Pink Crystal Palace shines unobstructed!
    # =========================================================================
    rng = np.random.default_rng(2026)

    # 1. Mirror's Edge iconic gleaming white & reflective cyan glass skyscrapers with chamfered setbacks & accent strips
    tower_specs = [
        # Left (West) skyline framing the palace corridor
        (-54, -22,  32, 18, 16, 118, 0.15, 'glow_cyan'),
        (-74, -25,  62, 22, 20, 152, -0.10, 'glow_pink'),
        (-52, -24,  92, 17, 17, 108, 0.25, 'glow_cyan'),
        (-86, -26, 118, 24, 22, 168, 0.08, 'glow_cyan'),
        (-62, -25, 146, 20, 18, 126, -0.18, 'glow_gold'),
        (-108, -28, 72, 26, 24, 185, 0.20, 'glow_cyan'),
        (-50, -24, -18, 16, 16, 98, -0.12, 'glow_cyan'),
        (-78, -26, -34, 22, 20, 142, 0.18, 'glow_pink'),
        (-46, -24, -56, 18, 16, 112, 0.05, 'glow_cyan'),
        (-95, -28, -12, 24, 22, 158, -0.22, 'glow_cyan'),
        # Right (East) skyline framing the palace corridor
        ( 56, -22,  26, 18, 17, 124, -0.14, 'glow_cyan'),
        ( 76, -25,  58, 22, 20, 162, 0.12, 'glow_pink'),
        ( 54, -24,  88, 18, 16, 114, -0.20, 'glow_cyan'),
        ( 88, -26, 120, 24, 22, 174, -0.06, 'glow_cyan'),
        ( 64, -25, 148, 20, 18, 130, 0.15, 'glow_gold'),
        (112, -28,  76, 26, 24, 192, -0.18, 'glow_cyan'),
        ( 52, -24, -20, 17, 16, 104, 0.10, 'glow_cyan'),
        ( 80, -26, -38, 22, 20, 148, -0.16, 'glow_pink'),
        ( 48, -24, -60, 18, 18, 116, 0.08, 'glow_cyan'),
        ( 98, -28, -10, 24, 22, 160, 0.22, 'glow_cyan'),
        # Rear (-Z) skyline behind the Skywalk Promenade (seen during reverse & orbit K-Pop shots!)
        (-28, -24, -76, 18, 18, 122, 0.10, 'glow_cyan'),
        (  0, -26, -98, 26, 22, 165, 0.00, 'glow_pink'),
        ( 30, -24, -78, 19, 17, 128, -0.12, 'glow_cyan'),
        (-62, -26, -92, 22, 20, 144, 0.22, 'glow_cyan'),
        ( 64, -26, -94, 22, 20, 148, -0.22, 'glow_gold'),
    ]

    for i_t, (tx, ty, tz, w, d, h, ry, acc_mat) in enumerate(tower_specs):
        # Primary glass core tower
        mb.add_box('mirrors_glass', (tx, ty + h * 0.5, tz), (w, h, d), rot_y=ry, uv_scale=0.055)
        # Signature Mirror's Edge pure-white sculptural ceramic corner fins / stepped exoskeleton
        c_r, s_r = math.cos(ry), math.sin(ry)
        for sx_f in (-1, 1):
            fx = tx + (sx_f * w * 0.48) * c_r
            fz = tz - (sx_f * w * 0.48) * s_r
            mb.add_box('white_ceramic', (fx, ty + h * 0.52, fz), (w * 0.16, h * 1.04, d * 1.05), rot_y=ry, uv_scale=0.07)
        # Upper architectural setback / diagonal crown cap + antenna spire
        crown_h = h * 0.22
        mb.add_box('white_ceramic', (tx, ty + h + crown_h * 0.45, tz), (w * 0.72, crown_h, d * 0.72), rot_y=ry, uv_scale=0.08, bevel=w * 0.22)
        mb.add_cylinder('white_ceramic', (tx, ty + h + crown_h * 0.85, tz), 0.55, 0.08, 14.0 + (i_t % 3) * 6.0, segs=8)
        # Crisp glowing Mirror's Edge vertical accent light strip & rooftop halo beacon
        mb.add_box(acc_mat, (tx, ty + h * 0.56, tz), (w * 1.03, 0.85, d * 1.03), rot_y=ry, uv_scale=0.1)
        mb.add_box(acc_mat, (tx, ty + h * 0.86, tz), (w * 1.03, 0.75, d * 1.03), rot_y=ry, uv_scale=0.1)

    # 2. Dragon Ball / Capsule-Corp Streamlined Spherical & Egg-Shaped Futuristic Megadomes!
    dome_specs = [
        (-42, -12,  54, 13.5, 22.0),
        ( 44, -12,  52, 14.0, 23.0),
        (-38, -14, -16, 11.5, 19.0),
        ( 42, -14, -14, 12.0, 20.0),
        (-68, -10,  22, 16.0, 26.0),
        ( 70, -10,  24, 16.5, 27.0),
        (-46, -12, 118, 14.5, 24.0),
        ( 48, -12, 116, 14.5, 24.0),
    ]
    for dx, dy, dz, rad, h_egg in dome_specs:
        # Sweeping tripod pedestal pylon lifting the Capsule dome above the city canyons
        mb.add_cylinder('white_ceramic', (dx, dy - 26.0, dz), rad * 0.42, rad * 0.22, 27.0, segs=12)
        # Smooth aerodynamic Capsule-Corp white composite egg/sphere dome (lathe)
        dome_prof = []
        for s_i in range(13):
            t = s_i / 12.0
            a = -math.pi * 0.42 + t * math.pi * 0.92
            rr = max(0.05, rad * math.cos(a))
            hh = h_egg * 0.5 * (1.0 + math.sin(a))
            dome_prof.append((rr, hh))
        mb.add_lathe('white_ceramic', (dx, dy, dz), dome_prof, segs=24, uv_rep_u=3.0)
        # Signature panoramic cyan glass belt around the Capsule dome equator + glowing PSO2 ring
        mb.add_cylinder('mirrors_glass', (dx, dy + h_egg * 0.36, dz), rad * 1.015, rad * 1.015, h_egg * 0.22, segs=24, cap_top=False, uv_rep_u=4.0, uv_rep_v=0.4)
        mb.add_torus_ring('glow_cyan', (dx, dy + h_egg * 0.35, dz), rad * 1.05, 0.28, segs_u=36, segs_v=6)
        mb.add_torus_ring('glow_pink', (dx, dy + h_egg * 0.60, dz), rad * 0.96, 0.24, segs_u=36, segs_v=6)
        # Sleek Capsule rooftop antenna mast
        mb.add_cylinder('white_ceramic', (dx, dy + h_egg * 0.96, dz), 0.35, 0.08, 7.5, segs=8)

    # 3. Elevated Sweeping Curved White Monorail Sky-Rings & High-Altitude Skybridges!
    # Giant graceful circular maglev transit ring encircling the stage district (radius 64m & 92m)
    mb.add_torus_ring('white_ceramic', (0.0, -7.5, 16.0), 58.0, 0.95, segs_u=96, segs_v=10)
    mb.add_torus_ring('glow_cyan', (0.0, -6.55, 16.0), 58.0, 0.20, segs_u=96, segs_v=6)
    mb.add_torus_ring('white_ceramic', (0.0, 14.0, 32.0), 86.0, 0.85, segs_u=96, segs_v=10, tilt_x=0.05)
    mb.add_torus_ring('glow_pink', (0.0, 14.9, 32.0), 86.0, 0.22, segs_u=96, segs_v=6, tilt_x=0.05)

    # Skybridges linking flanking skyscraper clusters (Mirror's Edge signature!)
    for (p0, p1) in [
        ((-54, 42, 32), (-74, 48, 62)),
        (( 56, 46, 26), ( 76, 52, 58)),
        ((-52, 36, 92), (-86, 42, 118)),
        (( 54, 38, 88), ( 88, 44, 120)),
        ((-50, 30, -18), (-78, 34, -34)),
        (( 52, 32, -20), ( 80, 36, -38)),
    ]:
        mb.add_tube_path('white_ceramic', [p0, p1], [1.45, 1.45], segs=8)
        mb.add_tube_path('glow_cyan', [(p0[0], p0[1]-1.2, p0[2]), (p1[0], p1[1]-1.2, p1[2])], [0.25, 0.25], segs=6)

    # 4. Luminous Cloud-Sea & Lower City Ocean Reflection Plane (at y = -26m, gives serene floating sky-city expanse!)
    mb.add_box('water', (0.0, -26.0, 60.0), (580.0, 0.2, 580.0), uv_scale=0.01)

    # 5. Sweeping Photonic Sky-Highway leading visually from the city toward the Pink Crystal Palace!
    for side in (-1.0, 1.0):
        pts = [(side * (16.0 + 4.0 * math.sin(t * 2.5)), -10.0 + 4.0 * t, 42.0 + t * 140.0) for t in np.linspace(0, 1, 14)]
        mb.add_tube_path('white_ceramic', pts, [0.95] * len(pts), segs=8)
        mb.add_tube_path('glow_pink' if side > 0 else 'glow_cyan', [(p[0], p[1] + 0.85, p[2]) for p in pts], [0.22] * len(pts), segs=6)

    # 6. HERO DISTANT LANDMARK: THE PINK CRYSTAL PALACE!
    build_pink_crystal_palace(mb, center=(0.0, -22.0, 248.0))

    return mb.finalize()


if __name__ == '__main__':
    batches = build_stage_and_city()
    total_v = sum(len(b['pos']) for b in batches.values())
    total_t = sum(len(b['indices']) for b in batches.values())
    print(f"World built: {len(batches)} material batches, {total_v:,} vertices, {total_t:,} triangles")
    for k, b in sorted(batches.items()):
        print(f"  {k:18s}: {len(b['pos']):7,d} verts, {len(b['indices']):7,d} tris")
