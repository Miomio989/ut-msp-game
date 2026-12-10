"""
Sculpted 3D Dark-Fantasy Palace Estate Builder for "Sparkling Spirit".
Constructs a single continuous, impossibly enormous palace grounds blending Demon's Souls,
Castlevania (PS2 3D era), DMC3/4, Bayonetta, and Final Fantasy XIII/XIV monumental architecture.
Caches batched meshes (by PBR material) + separate animated world props (doors, curtains, flames)
into /tmp/sparkling_cache/world_estate.pkl for sub-second loading across parallel render workers.
"""
import os, math, pickle
import numpy as np
from estate_layout import (
    ground_height, terrain_height_exterior, RIVER_Y, BENCH_POS, BENCH_YAW,
    FOUNTAIN_POS, DOOR_Z, DOOR_Y, DOOR_HALF_W, DOOR_H, DINING_TABLE_E,
    DINING_TABLE_W, DINING_TABLE_H, CURTAIN_Z, CURTAIN_Y
)
from hero_props import (
    make_lathe, make_tube, _compute_smooth_normals, _compute_tangents, build_candelabra
)

WORLD_CACHE = "/tmp/sparkling_cache/world_estate.pkl"


class MeshBatcher:
    """Collects sculpted triangle meshes grouped by PBR material key."""
    def __init__(self):
        self.buckets = {}

    def add(self, mat, pos, nrm, uv, tris, tan=None):
        pos = np.asarray(pos, dtype=np.float32)
        nrm = np.asarray(nrm, dtype=np.float32)
        uv = np.asarray(uv, dtype=np.float32)
        tris = np.asarray(tris, dtype=np.uint32)
        if tan is None:
            tan = _compute_tangents(pos, nrm, uv, tris)
        else:
            tan = np.asarray(tan, dtype=np.float32)
        self.buckets.setdefault(mat, []).append((pos, nrm, tan, uv, tris))

    def add_box(self, mat, cx, cy, cz, sx, sy, sz, uv_scale=0.25, rot_y=0.0):
        """Beveled-UV architectural block with clean world-space triplanar UVs."""
        hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
        # 6 faces (4 verts each -> sharp architectural normals!)
        faces = [
            # +Z front
            ([[-hx,-hy, hz],[ hx,-hy, hz],[ hx, hy, hz],[-hx, hy, hz]], [0,0,1], (sx, sy)),
            # -Z back
            ([[ hx,-hy,-hz],[-hx,-hy,-hz],[-hx, hy,-hz],[ hx, hy,-hz]], [0,0,-1], (sx, sy)),
            # +X right
            ([[ hx,-hy, hz],[ hx,-hy,-hz],[ hx, hy,-hz],[ hx, hy, hz]], [1,0,0], (sz, sy)),
            # -X left
            ([[-hx,-hy,-hz],[-hx,-hy, hz],[-hx, hy, hz],[-hx, hy,-hz]], [-1,0,0], (sz, sy)),
            # +Y top
            ([[-hx, hy, hz],[ hx, hy, hz],[ hx, hy,-hz],[-hx, hy,-hz]], [0,1,0], (sx, sz)),
            # -Y bottom
            ([[-hx,-hy,-hz],[ hx,-hy,-hz],[ hx,-hy, hz],[-hx,-hy, hz]], [0,-1,0], (sx, sz)),
        ]
        ca, sa = math.cos(rot_y), math.sin(rot_y)
        ps, ns, us, fs = [], [], [], []
        idx = 0
        for pts, n, (uw, vh) in faces:
            for p in pts:
                rx = p[0] * ca + p[2] * sa + cx
                rz = -p[0] * sa + p[2] * ca + cz
                ps.append([rx, p[1] + cy, rz])
                rn = [n[0] * ca + n[2] * sa, n[1], -n[0] * sa + n[2] * ca]
                ns.append(rn)
            us.extend([[0, 0], [uw * uv_scale, 0], [uw * uv_scale, vh * uv_scale], [0, vh * uv_scale]])
            fs.extend([[idx, idx + 1, idx + 2], [idx, idx + 2, idx + 3]])
            idx += 4
        self.add(mat, ps, ns, us, fs)

    def add_quad(self, mat, p0, p1, p2, p3, uv0=(0,0), uv1=(1,0), uv2=(1,1), uv3=(0,1), double_sided=False):
        p = np.array([p0, p1, p2, p3], dtype=np.float32)
        n = np.cross(p[1] - p[0], p[2] - p[0])
        nl = np.linalg.norm(n)
        n = n / max(float(nl), 1e-6)
        # Ensure horizontal floor/water/carpet quads always face UP (+Y)!
        if abs(n[1]) > 0.7 and n[1] < 0.0:
            p = p[[0, 3, 2, 1]]
            uv0, uv1, uv2, uv3 = uv0, uv3, uv2, uv1
            n = -n
        nrms = np.tile(n, (4, 1)).astype(np.float32)
        uvs = np.array([uv0, uv1, uv2, uv3], dtype=np.float32)
        tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
        self.add(mat, p, nrms, uvs, tris)
        if double_sided:
            self.add(mat, p, -nrms, uvs, np.array([[0, 2, 1], [0, 3, 2]], dtype=np.uint32))

    def add_mesh(self, mat, mesh_tuple, offset=(0, 0, 0), scale=(1, 1, 1), rot_y=0.0):
        pos, nrm, tan, uv, tris = mesh_tuple
        p = pos.copy() * np.array(scale, dtype=np.float32)
        n = nrm.copy()
        t = tan.copy()
        if abs(rot_y) > 1e-5:
            ca, sa = math.cos(rot_y), math.sin(rot_y)
            p = np.stack([p[:, 0] * ca + p[:, 2] * sa, p[:, 1], -p[:, 0] * sa + p[:, 2] * ca], axis=-1)
            n = np.stack([n[:, 0] * ca + n[:, 2] * sa, n[:, 1], -n[:, 0] * sa + n[:, 2] * ca], axis=-1)
            t = np.stack([t[:, 0] * ca + t[:, 2] * sa, t[:, 1], -t[:, 0] * sa + t[:, 2] * ca, t[:, 3]], axis=-1)
        p += np.array(offset, dtype=np.float32)
        self.add(mat, p, n, uv, tris, tan=t)

    def finalize(self):
        out = {}
        for mat, items in self.buckets.items():
            ps, ns, ts, us, fs = [], [], [], [], []
            off = 0
            for pos, nrm, tan, uv, tris in items:
                ps.append(pos); ns.append(nrm); ts.append(tan); us.append(uv)
                fs.append(tris + off)
                off += len(pos)
            out[mat] = (
                np.vstack(ps).astype(np.float32),
                np.vstack(ns).astype(np.float32),
                np.vstack(ts).astype(np.float32),
                np.vstack(us).astype(np.float32),
                np.vstack(fs).astype(np.uint32),
            )
        return out


# ---------- Architectural Sculpted Builders ----------

def add_gothic_column(B, x, y_base, z, height, radius=0.46):
    """Sculpted plinth + fluted lathe shaft + Corinthian/Gothic carved capital."""
    B.add_box("obsidian_ashlar", x, y_base + 0.32, z, radius * 2.8, 0.64, radius * 2.8, 0.4)
    B.add_box("gold_metal", x, y_base + 0.68, z, radius * 2.5, 0.10, radius * 2.5, 0.8)
    prof = [
        (radius * 1.18, 0.72), (radius * 1.02, 0.92),
        (radius * 0.96, height * 0.35), (radius * 0.88, height * 0.82),
        (radius * 1.15, height - 0.65), (radius * 1.38, height - 0.25), (radius * 1.42, height),
    ]
    B.add_mesh("obsidian_ashlar", make_lathe(prof, segs=14, uv_v_scale=height * 0.35), (x, y_base, z))
    B.add_box("gold_metal", x, y_base + height - 0.14, z, radius * 2.9, 0.14, radius * 2.9, 0.8)


def add_pointed_arch_rib(B, mat, p_left, p_right, apex_y, thickness=0.55, segs=14):
    """True Gothic pointed arch swept along twin converging Bezier arcs."""
    pL = np.array(p_left, dtype=np.float32)
    pR = np.array(p_right, dtype=np.float32)
    mid = 0.5 * (pL + pR)
    apex = np.array([mid[0], apex_y, mid[2]], dtype=np.float32)
    for start in (pL, pR):
        ctrl = np.array([start[0] * 0.72 + apex[0] * 0.28,
                         start[1] * 0.22 + apex[1] * 0.78,
                         start[2] * 0.72 + apex[2] * 0.28], dtype=np.float32)
        pts = []
        for k in range(segs + 1):
            t = k / segs
            pt = ((1 - t) ** 2) * start + 2 * (1 - t) * t * ctrl + (t ** 2) * apex
            pts.append(pt)
        B.add_mesh(mat, make_tube(pts, [thickness * 0.52] * len(pts), segs=8))


def add_flying_buttress(B, x_pier, y_base, z, x_wall, y_top, arch_h=7.5):
    """Sculpted Demon's Souls / Castlevania Gothic flying buttress + pinnacle finial."""
    # Outer buttress pier + Gothic pinnacle spire
    pier_h = y_top - y_base + 3.2
    B.add_box("obsidian_ashlar", x_pier, y_base + pier_h * 0.5, z, 2.2, pier_h, 2.2, 0.22)
    pin_prof = [(1.15, 0.0), (0.85, 1.5), (0.35, 5.2), (0.04, 7.6)]
    B.add_mesh("obsidian_ashlar", make_lathe(pin_prof, segs=4, uv_v_scale=2.0), (x_pier, y_base + pier_h, z), rot_y=0.785)
    B.add_mesh("gold_metal", make_lathe([(0.16, 0.0), (0.02, 1.4)], segs=8), (x_pier, y_base + pier_h + 7.4, z))
    # Sweeping curved stone flyer arch connecting pier -> palace wall
    p0 = np.array([x_pier, y_top - 4.2, z], dtype=np.float32)
    p2 = np.array([x_wall, y_top + 1.2, z], dtype=np.float32)
    ctrl = np.array([0.45 * x_pier + 0.55 * x_wall, y_top + arch_h * 0.45, z], dtype=np.float32)
    pts = [((1 - t) ** 2) * p0 + 2 * (1 - t) * t * ctrl + (t ** 2) * p2 for t in np.linspace(0, 1, 14)]
    B.add_mesh("obsidian_ashlar", make_tube(pts, [0.75] * len(pts), segs=8))
    # Lower secondary strut arch
    p0b = np.array([x_pier, y_top - 9.0, z], dtype=np.float32)
    p2b = np.array([x_wall, y_top - 4.5, z], dtype=np.float32)
    ctrlb = np.array([0.45 * x_pier + 0.55 * x_wall, y_top - 4.0, z], dtype=np.float32)
    ptsb = [((1 - t) ** 2) * p0b + 2 * (1 - t) * t * ctrlb + (t ** 2) * p2b for t in np.linspace(0, 1, 12)]
    B.add_mesh("obsidian_ashlar", make_tube(ptsb, [0.55] * len(ptsb), segs=8))


def add_cathedral_spire(B, cx, y_base, cz, radius, body_h, spire_h, crystal_ribs=False, segs=8):
    """Impossibly monumental Gothic-FFXIV octagonal tower with belfry gallery, spires & optional glowing crystal ribs."""
    # Main tower shaft with facade lancet windows
    shaft_prof = [
        (radius * 1.18, 0.0), (radius * 1.06, body_h * 0.12),
        (radius * 1.0, body_h * 0.85), (radius * 1.12, body_h * 0.92),
        (radius * 1.16, body_h),
    ]
    B.add_mesh("palace_facade", make_lathe(shaft_prof, segs=segs, uv_v_scale=max(1.5, body_h / 18.0)), (cx, y_base, cz))
    # Carved stone cornice rings + gilded gallery trims
    for frac in (0.35, 0.70, 0.94):
        ry = y_base + body_h * frac
        r_ring = radius * (1.20 if frac > 0.9 else 1.08)
        B.add_mesh("gold_metal", make_lathe([(r_ring, -0.35), (r_ring * 1.05, 0.0), (r_ring, 0.35)], segs=segs), (cx, ry, cz))
    # 4 corner pinnacle turret spires around belfry crown (classic Castlevania / FFXIV silhouette!)
    for k in range(4):
        a = k * math.pi * 0.5 + math.pi * 0.25
        px, pz = cx + radius * 1.02 * math.cos(a), cz + radius * 1.02 * math.sin(a)
        B.add_mesh("obsidian_ashlar", make_lathe([(radius * 0.24, 0.0), (radius * 0.19, spire_h * 0.32), (0.05, spire_h * 0.56)], segs=6),
                   (px, y_base + body_h * 0.88, pz))
    # Towering concave Gothic-FFXIV needle spire roof (slate tiles)
    sp_prof = [
        (radius * 1.15, 0.0), (radius * 0.78, spire_h * 0.22),
        (radius * 0.42, spire_h * 0.55), (radius * 0.14, spire_h * 0.85),
        (0.05, spire_h),
    ]
    B.add_mesh("slate_roof", make_lathe(sp_prof, segs=segs, uv_v_scale=spire_h / 9.0), (cx, y_base + body_h, cz))
    # Gilded needle finial at very peak
    B.add_mesh("gold_metal", make_lathe([(0.22, 0.0), (0.38, 1.0), (0.14, 2.2), (0.02, 6.5)], segs=8),
               (cx, y_base + body_h + spire_h - 0.5, cz))
    # Optional FFXIII/FFXIV crystalline glowing filigree ribs racing up the colossal spire
    if crystal_ribs:
        for k in range(segs):
            a = k * 2.0 * math.pi / segs
            ca, sa = math.cos(a), math.sin(a)
            pts = [
                [cx + radius * 1.10 * ca, y_base + body_h * 0.15, cz + radius * 1.10 * sa],
                [cx + radius * 1.14 * ca, y_base + body_h * 0.65, cz + radius * 1.14 * sa],
                [cx + radius * 1.22 * ca, y_base + body_h * 0.98, cz + radius * 1.22 * sa],
                [cx + radius * 0.48 * ca, y_base + body_h + spire_h * 0.52, cz + radius * 0.48 * sa],
                [cx + 0.12 * ca, y_base + body_h + spire_h * 0.94, cz + 0.12 * sa],
            ]
            B.add_mesh("crystal_spire_glow", make_tube(pts, [0.16, 0.18, 0.22, 0.14, 0.06], segs=5))


def add_ancient_oak(B, x, y, z, scale=1.0, seed=1):
    """
    Demon's Souls gnarled ancient oak:
    - Multi-segment twisting Bezier trunk
    - 5 flared surface roots gripping the bank
    - 3 levels of forked limbs
    - 44 curved 3D-volume bent leaf cluster cards with outward hemispherical crown normals!
    """
    rng = np.random.default_rng(seed)
    h_trunk = 9.5 * scale
    lean_x = rng.uniform(-1.2, 1.2) * scale
    lean_z = rng.uniform(-1.0, 1.0) * scale

    # Twisted trunk polyline
    t_pts, t_r = [], []
    for k in range(10):
        t = k / 9.0
        px = x + lean_x * (t ** 1.3) + 0.45 * scale * math.sin(t * math.pi * 1.8 + seed)
        pz = z + lean_z * (t ** 1.3) + 0.40 * scale * math.cos(t * math.pi * 1.5 + seed)
        py = y - 0.4 + h_trunk * t
        r = (1.18 * (1.0 - 0.58 * t) + 0.35 * math.exp(-t * 8.0)) * scale
        t_pts.append([px, py, pz]); t_r.append(r)
    B.add_mesh("ancient_bark", make_tube(t_pts, t_r, segs=10))

    # 5 Gnarled surface roots flaring outward into earth
    for k in range(5):
        a = k * 2.0 * math.pi / 5.0 + rng.uniform(-0.25, 0.25)
        ca, sa = math.cos(a), math.sin(a)
        r_pts = [
            [x + ca * 0.55 * scale, y + 1.3 * scale, z + sa * 0.55 * scale],
            [x + ca * 1.55 * scale, y + 0.35 * scale, z + sa * 1.55 * scale],
            [x + ca * 2.85 * scale, y - 0.35 * scale, z + sa * 2.85 * scale],
        ]
        B.add_mesh("ancient_bark", make_tube(r_pts, [0.46 * scale, 0.28 * scale, 0.09 * scale], segs=6))

    # Forked primary & secondary canopy limbs + 3D-bent oak leaf cluster cards
    crown_center = np.array([t_pts[-1][0], t_pts[-1][1] + 2.2 * scale, t_pts[-1][2]], dtype=np.float32)
    foliage_anchors = []
    n_main = 7
    for b in range(n_main):
        az = b * 2.0 * math.pi / n_main + rng.uniform(-0.25, 0.25)
        start_i = 6 + (b % 3)
        p0 = np.array(t_pts[start_i], dtype=np.float32)
        reach = rng.uniform(4.8, 7.6) * scale
        rise = rng.uniform(2.6, 5.4) * scale
        ca, sa = math.cos(az), math.sin(az)
        p1 = p0 + np.array([ca * reach * 0.48, rise * 0.65, sa * reach * 0.48], np.float32)
        p2 = p0 + np.array([ca * reach, rise, sa * reach], np.float32)
        B.add_mesh("ancient_bark", make_tube([p0, p1, p2], [0.42 * scale, 0.26 * scale, 0.11 * scale], segs=6))
        foliage_anchors.append((p2, 3.6 * scale))
        foliage_anchors.append((0.5 * (p1 + p2) + np.array([0, 0.8 * scale, 0]), 3.2 * scale))
        # Two forked sub-branches
        for side in (-0.65, 0.65):
            sa2 = az + side
            p3 = p1 + np.array([math.cos(sa2) * reach * 0.52, rise * 0.58, math.sin(sa2) * reach * 0.52], np.float32)
            B.add_mesh("ancient_bark", make_tube([p1, 0.5 * (p1 + p3) + np.array([0, 0.5 * scale, 0]), p3],
                                                 [0.24 * scale, 0.14 * scale, 0.06 * scale], segs=5))
            foliage_anchors.append((p3, 3.0 * scale))
    # Upper crown apex boughs
    foliage_anchors.append((crown_center + np.array([0, 2.2 * scale, 0]), 4.2 * scale))
    foliage_anchors.append((crown_center + np.array([1.5 * scale, 1.5 * scale, -1.2 * scale]), 3.8 * scale))
    foliage_anchors.append((crown_center + np.array([-1.6 * scale, 1.6 * scale, 1.3 * scale]), 3.8 * scale))

    # Build 3D-BENT curved leaf cluster cards (3x3 dome-bent patches per cluster with smooth hemispherical crown normals!)
    for anc, sz in foliage_anchors:
        for card_i in range(2):
            yaw = rng.uniform(0, 2.0 * math.pi)
            pitch = rng.uniform(-0.45, 0.45)
            ca, sa = math.cos(yaw), math.sin(yaw)
            cp, sp = math.cos(pitch), math.sin(pitch)
            right = np.array([ca, 0.0, -sa], np.float32)
            up = np.array([sa * sp, cp, ca * sp], np.float32)
            fwd = np.cross(right, up)
            # 3x3 curved bent leaf card (real 3D cup curvature, NOT flat billboards!)
            pos_c, nrm_c, uv_c, tri_c = [], [], [], []
            for iv in range(3):
                v = iv / 2.0
                for iu in range(3):
                    u = iu / 2.0
                    du, dv = (u - 0.5) * sz, (v - 0.5) * sz
                    bend = -0.24 * sz * ((u - 0.5) ** 2 + (v - 0.5) ** 2)
                    pt = anc + right * du + up * dv + fwd * bend
                    # Outward hemispherical crown normal -> smooth volumetric painterly tree lighting!
                    cn = pt - crown_center
                    cn[1] = max(cn[1] + 1.5 * scale, 0.35)
                    cn = cn / max(float(np.linalg.norm(cn)), 1e-5)
                    pos_c.append(pt); nrm_c.append(cn); uv_c.append([u, 1.0 - v])
            for iv in range(2):
                for iu in range(2):
                    a = iv * 3 + iu
                    tri_c.extend([[a, a + 1, a + 3], [a + 1, a + 4, a + 3]])
                    # Double-sided
                    tri_c.extend([[a, a + 3, a + 1], [a + 1, a + 3, a + 4]])
            B.add("oak_foliage", pos_c, nrm_c, uv_c, tri_c)


def add_rose_bush_mound(B, x, y, z, radius=1.25, height=1.15, seed=1):
    """3D-bent layered rose bush foliage cards arranged as an organic blooming shrub."""
    rng = np.random.default_rng(seed)
    center = np.array([x, y + height * 0.45, z], dtype=np.float32)
    for k in range(6):
        yaw = k * math.pi / 3.0 + rng.uniform(-0.2, 0.2)
        pitch = rng.uniform(-0.32, 0.38)
        ca, sa = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)
        rgt = np.array([ca, 0.0, -sa], np.float32)
        up = np.array([sa * sp, cp, ca * sp], np.float32)
        fwd = np.cross(rgt, up)
        off = np.array([rng.uniform(-0.25, 0.25) * radius, rng.uniform(0.0, 0.22) * height, rng.uniform(-0.25, 0.25) * radius], np.float32)
        pos_c, nrm_c, uv_c, tri_c = [], [], [], []
        for iv in range(3):
            v = iv / 2.0
            for iu in range(3):
                u = iu / 2.0
                du, dv = (u - 0.5) * radius * 1.75, (v - 0.5) * height * 1.35
                bend = -0.32 * radius * ((u - 0.5) ** 2 + (v - 0.5) ** 2)
                pt = center + off + rgt * du + up * dv + fwd * bend
                cn = pt - np.array([x, y, z], np.float32)
                cn[1] = max(cn[1], 0.35)
                cn /= max(float(np.linalg.norm(cn)), 1e-5)
                pos_c.append(pt); nrm_c.append(cn); uv_c.append([u, 1.0 - v])
        for iv in range(2):
            for iu in range(2):
                a = iv * 3 + iu
                tri_c.extend([[a, a + 1, a + 3], [a + 1, a + 4, a + 3],
                              [a, a + 3, a + 1], [a + 1, a + 3, a + 4]])
        B.add("rose_foliage", pos_c, nrm_c, uv_c, tri_c)


def add_gothic_lamp_post(B, x, y, z, flames_out, scale=1.0):
    """Ornate dark-iron & gilded Gothic twilight street lamp with glowing lantern glass."""
    prof = [
        (0.28, 0.0), (0.24, 0.45), (0.14, 0.72), (0.10, 1.6),
        (0.08, 3.2), (0.18, 3.45), (0.12, 3.60),
    ]
    B.add_mesh("dark_iron", make_lathe([(r * scale, h * scale) for r, h in prof], segs=10), (x, y, z))
    # Glowing lantern housing + pointed gilded cap
    B.add_mesh("lantern_glow", make_lathe([(0.16 * scale, 3.60 * scale), (0.24 * scale, 4.18 * scale), (0.18 * scale, 4.30 * scale)], segs=6), (x, y, z))
    B.add_mesh("gold_metal", make_lathe([(0.29 * scale, 4.28 * scale), (0.16 * scale, 4.62 * scale), (0.02 * scale, 4.92 * scale)], segs=6), (x, y, z))
    flames_out.append({"pos": [x, y + 3.92 * scale, z], "size": 0.34 * scale, "kind": "lamp"})


def add_iron_brazier(B, x, y, z, flames_out):
    """Demon's Souls wrought-iron flaming brazier on carved stone pedestal."""
    B.add_box("obsidian_ashlar", x, y + 0.55, z, 0.92, 1.10, 0.92, 0.5)
    prof = [(0.16, 1.10), (0.48, 1.38), (0.56, 1.62), (0.48, 1.66), (0.22, 1.44)]
    B.add_mesh("dark_iron", make_lathe(prof, segs=12), (x, y, z))
    flames_out.append({"pos": [x, y + 1.88, z], "size": 0.68, "kind": "brazier"})


def add_chandelier(B, x, y, z, flames_out, radius=2.6):
    """Multi-tier Gothic-Castlevania gilded crystal chandelier hanging from vaulted ceiling."""
    # Suspension chain + central gilded baluster
    B.add_mesh("gold_metal", make_lathe([(0.06, 0.0), (0.06, 4.8)], segs=8), (x, y, z))
    B.add_mesh("gold_metal", make_lathe([(0.04, -1.3), (0.36, -0.7), (0.18, -0.2), (0.45, 0.2), (0.16, 0.8)], segs=14), (x, y, z))
    # Two concentric ornate candle rings
    for r_ring, y_off, n_c in [(radius, -0.35, 12), (radius * 0.58, 0.45, 8)]:
        r_pts = [[x + r_ring * math.cos(2 * math.pi * k / 24), y + y_off, z + r_ring * math.sin(2 * math.pi * k / 24)] for k in range(25)]
        B.add_mesh("gold_metal", make_tube(r_pts, [0.075] * len(r_pts), segs=6))
        for k in range(n_c):
            a = 2 * math.pi * k / n_c
            cx, cz = x + r_ring * math.cos(a), z + r_ring * math.sin(a)
            # Spoke arm
            B.add_mesh("gold_metal", make_tube([[x, y + y_off + 0.15, z], [cx, y + y_off, cz]], [0.04, 0.03], segs=5))
            # Wax candle + flame
            B.add_mesh("ivory_wax", make_lathe([(0.032, 0.0), (0.030, 0.28)], segs=6), (cx, y + y_off + 0.04, cz))
            flames_out.append({"pos": [cx, y + y_off + 0.38, cz], "size": 0.28, "kind": "candle"})


def add_balustrade_run(B, p0, p1, y_fn, post_step=2.6):
    """Carved Gothic stone balustrade railing between p0=(x0,z0) and p1=(x1,z1)."""
    x0, z0 = p0; x1, z1 = p1
    dist = math.hypot(x1 - x0, z1 - z0)
    n_seg = max(2, int(round(dist / post_step)))
    ang = math.atan2(x1 - x0, z1 - z0)
    for i in range(n_seg):
        t0, t1 = i / n_seg, (i + 1) / n_seg
        xm, zm = x0 + (x1 - x0) * 0.5 * (t0 + t1), z0 + (z1 - z0) * 0.5 * (t0 + t1)
        ym = y_fn(xm, zm)
        seg_l = dist / n_seg
        # Base curb + top coping rail
        B.add_box("obsidian_ashlar", xm, ym + 0.14, zm, 0.42, 0.28, seg_l, 0.5, rot_y=ang)
        B.add_box("obsidian_ashlar", xm, ym + 1.06, zm, 0.46, 0.16, seg_l + 0.04, 0.5, rot_y=ang)
        # Sculpted lathed balusters inside bay
        for j in (0.25, 0.50, 0.75):
            tb = t0 + (t1 - t0) * j
            bx, bz = x0 + (x1 - x0) * tb, z0 + (z1 - z0) * tb
            by = y_fn(bx, bz)
            B.add_mesh("obsidian_ashlar", make_lathe([(0.10, 0.26), (0.06, 0.45), (0.11, 0.65), (0.06, 0.85), (0.10, 0.98)], segs=8),
                       (bx, by, bz))
    # Stone pier posts with gilded finial caps
    for i in range(n_seg + 1):
        t = i / n_seg
        px, pz = x0 + (x1 - x0) * t, z0 + (z1 - z0) * t
        py = y_fn(px, pz)
        B.add_box("obsidian_ashlar", px, py + 0.64, pz, 0.58, 1.28, 0.58, 0.5, rot_y=ang)
        B.add_mesh("gold_metal", make_lathe([(0.20, 0.0), (0.14, 0.16), (0.03, 0.36)], segs=6), (px, py + 1.28, pz))


# ---------- Build Complete Unified Estate ----------
def build_world(force=False):
    if os.path.exists(WORLD_CACHE) and not force:
        with open(WORLD_CACHE, "rb") as f:
            return pickle.load(f)

    print("Sculpting Monumental Dark-Fantasy Palace Estate...")
    B = MeshBatcher()
    flames = []  # Dynamic flickering flame sprites & warm point-light sources

    # =========================================================================
    # 1. EXTERIOR TERRAIN, RIVER GORGE & REFLECTIVE DARK RIVER WATER
    # =========================================================================
    nx, nz = 70, 90
    xs = np.linspace(-150.0, 150.0, nx, dtype=np.float32)
    zs = np.linspace(-135.0, 210.0, nz, dtype=np.float32)
    t_pos, t_uv, t_tri = [], [], []
    for iz, z in enumerate(zs):
        for ix, x in enumerate(xs):
            y = terrain_height_exterior(float(x), float(z))
            t_pos.append([x, y, z])
            t_uv.append([x * 0.08, z * 0.08])
    for iz in range(nz - 1):
        for ix in range(nx - 1):
            a = iz * nx + ix
            t_tri.extend([[a, a + nx, a + 1], [a + 1, a + nx, a + nx + 1]])
    t_pos = np.array(t_pos, np.float32); t_uv = np.array(t_uv, np.float32); t_tri = np.array(t_tri, np.uint32)
    t_nrm = _compute_smooth_normals(t_pos, t_tri)
    B.add("grass_earth", t_pos, t_nrm, t_uv, t_tri)

    # Reflective dark river surface sweeping through the gorge beneath the viaduct (z=-58..-14)
    B.add_quad("water_surface",
               [-165.0, RIVER_Y, -62.0], [165.0, RIVER_Y, -62.0],
               [165.0, RIVER_Y, -10.0], [-165.0, RIVER_Y, -10.0],
               (0, 0), (36, 0), (36, 6), (0, 6))

    # =========================================================================
    # 2. ZONE 1: ANCIENT OAKS, MISTY RIVERBANK & CARVED STONE BENCH (z=-90..-56)
    # =========================================================================
    # Paved obsidian cobblestone promenade approaching the bridge
    B.add_box("courtyard_marble", 0.0, -0.15, -72.0, 11.0, 0.30, 34.0, 0.25)
    # Side garden terrace for the sculpted stone bench
    B.add_box("courtyard_marble", -5.0, -0.14, -68.0, 7.5, 0.28, 9.0, 0.25)

    # Sculpted Carved Gothic Stone Bench at BENCH_POS (seat height exactly 0.46 m for Meiko's sitting IK!)
    bx, by, bz = BENCH_POS
    byaw = BENCH_YAW
    ca, sa = math.cos(byaw), math.sin(byaw)
    def bench_pt(lx, ly, lz):
        return (bx + lx * ca + lz * sa, by + ly, bz - lx * sa + lz * ca)
    # Bench seat slab (width 2.2m, depth 0.62m, top surface at y=0.46m)
    B.add_box("obsidian_ashlar", *bench_pt(0.0, 0.41, 0.0), 2.25, 0.10, 0.64, 0.8, rot_y=byaw)
    # Bench sculpted stone legs
    for sx_b in (-0.88, 0.88):
        B.add_box("obsidian_ashlar", *bench_pt(sx_b, 0.19, 0.0), 0.22, 0.38, 0.56, 0.9, rot_y=byaw)
        # Carved scrolled armrests
        B.add_box("obsidian_ashlar", *bench_pt(sx_b * 1.12, 0.62, -0.02), 0.16, 0.34, 0.60, 0.9, rot_y=byaw)
        B.add_mesh("gold_metal", make_lathe([(0.09, 0.0), (0.06, 0.14), (0.02, 0.24)], segs=8), bench_pt(sx_b * 1.12, 0.79, 0.22))
    # Ornate carved Gothic stone backrest with central pinnacle crest
    B.add_box("obsidian_ashlar", *bench_pt(0.0, 0.86, -0.28), 2.20, 0.80, 0.12, 0.6, rot_y=byaw)
    B.add_box("gold_metal", *bench_pt(0.0, 1.28, -0.28), 2.28, 0.06, 0.15, 0.8, rot_y=byaw)
    B.add_mesh("gold_metal", make_lathe([(0.16, 0.0), (0.10, 0.20), (0.02, 0.42)], segs=6), bench_pt(0.0, 1.31, -0.28))

    # 6 Monumental Gnarled Ancient Oaks framing the riverbank, bench & vista
    oaks = [
        (-11.5, -0.1, -72.0, 1.25, 11),
        (11.8, -0.1, -67.0, 1.18, 22),
        (-15.0, -0.2, -57.5, 1.35, 33),
        (14.5, -0.2, -56.5, 1.30, 44),
        (-22.0, 0.2, -82.0, 1.45, 55),
        (20.5, 0.2, -80.0, 1.40, 66),
    ]
    for ox, oy, oz, osc, osd in oaks:
        add_ancient_oak(B, ox, oy, oz, scale=osc, seed=osd)

    # Lush rose bushes & glowing twilight lamps flanking Zone 1 walkway
    for rx, rz, sd in [(-6.8, -73.0, 1), (-6.8, -64.0, 2), (6.4, -71.0, 3), (6.4, -62.0, 4), (-2.2, -73.5, 5)]:
        add_rose_bush_mound(B, rx, 0.0, rz, radius=1.35, height=1.2, seed=sd)
    for lx, lz in [(-5.4, -75.0), (5.4, -75.0), (-5.4, -60.0), (5.4, -60.0)]:
        add_gothic_lamp_post(B, lx, 0.0, lz, flames, scale=1.0)

    # =========================================================================
    # 3. ZONE 2: GRAND GOTHIC VIADUCT BRIDGE (z=-56..-16, y=0.0->3.0)
    # =========================================================================
    bridge_w = 9.4
    n_bseg = 20
    for i in range(n_bseg):
        z0 = -56.0 + 40.0 * (i / n_bseg)
        z1 = -56.0 + 40.0 * ((i + 1) / n_bseg)
        y0, y1 = ground_height(0.0, z0), ground_height(0.0, z1)
        # Sloped wet marble roadbed top quad + thick dark stone arch deck underneath
        B.add_quad("courtyard_marble",
                   [-bridge_w * 0.5, y0, z0], [bridge_w * 0.5, y0, z0],
                   [bridge_w * 0.5, y1, z1], [-bridge_w * 0.5, y1, z1],
                   (0, i * 0.5), (2.2, i * 0.5), (2.2, (i + 1) * 0.5), (0, (i + 1) * 0.5))
        zm = 0.5 * (z0 + z1); ym = 0.5 * (y0 + y1)
        B.add_box("obsidian_ashlar", 0.0, ym - 0.85, zm, bridge_w + 0.5, 1.70, (z1 - z0) + 0.08, 0.25)

    # 5 Monumental Gothic stone viaduct piers plunging down into the dark river + pointed under-arches
    pier_zs = [-52.0, -44.0, -36.0, -28.0, -20.0]
    for pz in pier_zs:
        py = ground_height(0.0, pz)
        h_pier = py - (RIVER_Y - 1.5)
        B.add_box("obsidian_ashlar", 0.0, (RIVER_Y - 1.5) + h_pier * 0.5, pz, bridge_w + 1.2, h_pier, 2.2, 0.22)
    for i in range(len(pier_zs) - 1):
        za, zb = pier_zs[i] + 1.0, pier_zs[i + 1] - 1.0
        apex_y = 0.5 * (ground_height(0, za) + ground_height(0, zb)) - 1.1
        for sx_a in (-bridge_w * 0.48, bridge_w * 0.48):
            add_pointed_arch_rib(B, "obsidian_ashlar", [sx_a, RIVER_Y + 0.6, za], [sx_a, RIVER_Y + 0.6, zb], apex_y, thickness=0.95)

    # Carved balustrades, lamps & flaming iron braziers lining both sides of the bridge
    for sx_b in (-bridge_w * 0.5 + 0.25, bridge_w * 0.5 - 0.25):
        add_balustrade_run(B, (sx_b, -55.5), (sx_b, -16.5), ground_height, post_step=3.2)
    for bz_l in (-50.0, -36.0, -22.0):
        by_l = ground_height(0.0, bz_l)
        add_iron_brazier(B, -bridge_w * 0.5 + 0.55, by_l, bz_l, flames)
        add_iron_brazier(B, bridge_w * 0.5 - 0.55, by_l, bz_l, flames)
    for bz_p in (-43.0, -29.0):
        by_p = ground_height(0.0, bz_p)
        add_gothic_lamp_post(B, -bridge_w * 0.5 + 0.4, by_p, bz_p, flames, scale=1.05)
        add_gothic_lamp_post(B, bridge_w * 0.5 - 0.4, by_p, bz_p, flames, scale=1.05)

    # =========================================================================
    # 4. ZONE 3: LUXURIOUS COURTYARD PLAZA, 3-TIER FOUNTAIN & ROSE GARDENS (z=-16..+32, y=3.0)
    # =========================================================================
    B.add_box("courtyard_marble", 0.0, 2.70, 8.0, 48.0, 0.60, 48.0, 0.24)
    # Retaining terrace foundation dropping cleanly into gorge
    B.add_box("obsidian_ashlar", 0.0, -1.5, 8.0, 49.0, 8.2, 49.0, 0.16)
    # Royal crimson carpet runner leading from fountain to Grand Staircase
    B.add_quad("crimson_carpet", [-3.2, 3.015, 11.0], [3.2, 3.015, 11.0], [3.2, 3.015, 32.0], [-3.2, 3.015, 32.0],
               (0, 0), (1, 0), (1, 3.2), (0, 3.2))

    # Sculpted 3-Tier Baroque Fountain at FOUNTAIN_POS = (0, 3.0, 4.0)
    fx, fy, fz = FOUNTAIN_POS
    # Outer sculpted marble rim basin (radius 4.6m)
    rim_prof = [(4.75, 0.0), (4.85, 0.20), (4.65, 0.85), (4.78, 0.96), (4.22, 0.96), (4.22, 0.22), (0.1, 0.22)]
    B.add_mesh("obsidian_ashlar", make_lathe(rim_prof, segs=24, uv_v_scale=2.0), (fx, fy, fz))
    B.add_mesh("gold_metal", make_lathe([(4.80, 0.92), (4.84, 0.98), (4.20, 0.98)], segs=24), (fx, fy, fz))
    # Shimmering circular water surface inside fountain basin
    w_pts = [[fx, fy + 0.78, fz]]
    w_uvs = [[0.5, 0.5]]
    w_tris = []
    for k in range(25):
        a = 2 * math.pi * k / 24.0
        w_pts.append([fx + 4.30 * math.cos(a), fy + 0.78, fz + 4.30 * math.sin(a)])
        w_uvs.append([0.5 + 0.45 * math.cos(a), 0.5 + 0.45 * math.sin(a)])
        if k > 0:
            w_tris.append([0, k + 1, k])
    w_nrm = np.tile(np.array([0, 1, 0], np.float32), (len(w_pts), 1))
    B.add("water_surface", w_pts, w_nrm, w_uvs, w_tris)
    # Multi-tier sculpted fluted fountain pedestal & 3 cascading bowls
    tier_prof = [
        (1.35, 0.20), (1.10, 0.75), (0.62, 1.35), (0.55, 1.85),
        (2.35, 2.08), (2.45, 2.26), (2.20, 2.26), (1.85, 2.02),
        (0.48, 2.15), (0.40, 3.05), (1.42, 3.25), (1.50, 3.40),
        (1.32, 3.40), (0.35, 3.25), (0.28, 4.05), (0.76, 4.22),
        (0.80, 4.34), (0.22, 4.36), (0.36, 4.65), (0.04, 5.20),
    ]
    B.add_mesh("obsidian_ashlar", make_lathe(tier_prof, segs=20, uv_v_scale=4.0), (fx, fy, fz))
    B.add_mesh("gold_metal", make_lathe([(0.02, 4.60), (0.32, 4.88), (0.18, 5.12), (0.02, 5.65)], segs=12), (fx, fy, fz))
    # Graceful parabolic sparkling water jets arching into the basin (8 jets!)
    for k in range(8):
        a = k * math.pi / 4.0
        ca, sa = math.cos(a), math.sin(a)
        jet_pts = [[fx + (0.65 + 2.4 * t) * ca, fy + 3.25 + 0.65 * t - 3.12 * t * t, fz + (0.65 + 2.4 * t) * sa] for t in np.linspace(0, 1, 12)]
        B.add_mesh("water_surface", make_tube(jet_pts, [0.055 * (1.0 - 0.35 * t) for t in np.linspace(0, 1, 12)], segs=6))

    # Cloister Gothic Arcades framing West (x=-22.5) & East (x=+22.5) sides of Courtyard Plaza
    for sx_c in (-22.5, 22.5):
        B.add_box("palace_facade", sx_c + (1.2 if sx_c > 0 else -1.2), 3.0 + 7.5, 8.0, 2.4, 15.0, 48.0, 0.08)
        B.add_box("slate_roof", sx_c + (1.2 if sx_c > 0 else -1.2), 3.0 + 16.2, 8.0, 3.6, 2.8, 49.0, 0.14)
        for cz_c in range(-12, 32, 7):
            add_gothic_column(B, sx_c - (1.8 if sx_c > 0 else -1.8), 3.0, cz_c, 7.2, radius=0.42)
            if cz_c < 26:
                add_pointed_arch_rib(B, "obsidian_ashlar",
                                     [sx_c - (1.8 if sx_c > 0 else -1.8), 8.8, cz_c],
                                     [sx_c - (1.8 if sx_c > 0 else -1.8), 8.8, cz_c + 7.0],
                                     10.8, thickness=0.45)

    # Formal Rose Garden beds + Courtyard lamps & south balustrade edge
    for sx_g in (-13.5, 13.5):
        for gz in (-6.0, 4.0, 14.0, 23.0):
            B.add_box("obsidian_ashlar", sx_g, 3.22, gz, 5.4, 0.44, 5.4, 0.5)
            add_rose_bush_mound(B, sx_g - 1.1, 3.35, gz - 0.8, radius=1.25, height=1.15, seed=int(abs(sx_g * 7 + gz)))
            add_rose_bush_mound(B, sx_g + 1.1, 3.35, gz + 0.8, radius=1.25, height=1.15, seed=int(abs(sx_g * 13 + gz)))
    for lx, lz in [(-8.2, -13.5), (8.2, -13.5), (-8.5, 4.0), (8.5, 4.0), (-8.5, 22.0), (8.5, 22.0), (-6.8, 31.0), (6.8, 31.0)]:
        add_gothic_lamp_post(B, lx, 3.0, lz, flames, scale=1.15)
    add_balustrade_run(B, (-22.0, -15.6), (-5.2, -15.6), lambda x, z: 3.0, post_step=3.2)
    add_balustrade_run(B, (5.2, -15.6), (22.0, -15.6), lambda x, z: 3.0, post_step=3.2)

    # Grand Ceremonial Entrance Staircase (z=32..44, y=3.0->6.0)
    n_steps = 15
    for s in range(n_steps):
        sz0 = 32.0 + 12.0 * (s / n_steps)
        sz1 = 32.0 + 12.0 * ((s + 1) / n_steps)
        sy = 3.0 + 3.0 * ((s + 1) / n_steps)
        B.add_box("obsidian_ashlar", 0.0, sy * 0.5 + 1.4, 0.5 * (sz0 + sz1), 13.6, sy - 2.8, (sz1 - sz0) + 0.05, 0.3)
        # Crimson carpet stair tread
        B.add_quad("crimson_carpet", [-3.2, sy + 0.015, sz0], [3.2, sy + 0.015, sz0],
                   [3.2, sy + 0.015, sz1], [-3.2, sy + 0.015, sz1],
                   (0, s * 0.25), (1, s * 0.25), (1, (s + 1) * 0.25), (0, (s + 1) * 0.25))
    add_balustrade_run(B, (-6.6, 32.2), (-6.6, 43.6), ground_height, post_step=2.8)
    add_balustrade_run(B, (6.6, 32.2), (6.6, 43.6), ground_height, post_step=2.8)
    add_iron_brazier(B, -6.6, 6.0, 42.5, flames)
    add_iron_brazier(B, 6.6, 6.0, 42.5, flames)

    # =========================================================================
    # 5. IMPOSSIBLY ENORMOUS PALACE EXTERIOR FACADE, SPIRES & FLYING BUTTRESSES
    # =========================================================================
    # Grand front wall at z=44 with OPEN central doorway portal (x=-2.75..+2.75, y=6.0..13.5)!
    B.add_box("palace_facade", -10.8, 6.0 + 19.0, 44.0, 16.0, 38.0, 2.2, 0.065)
    B.add_box("palace_facade",  10.8, 6.0 + 19.0, 44.0, 16.0, 38.0, 2.2, 0.065)
    # Upper central facade wall ABOVE doorway (y=13.5..46.0)
    B.add_box("palace_facade", 0.0, 13.5 + 16.25, 44.0, 6.0, 32.5, 2.2, 0.065)
    # Sculpted 3D Gothic vertical stone buttress piers & cornice ledges breaking up the facade!
    for bx_p in (-14.5, -7.8, -3.5, 3.5, 7.8, 14.5):
        ph_b = 40.0 if abs(bx_p) < 10.0 else 36.0
        B.add_box("obsidian_ashlar", bx_p, 6.0 + ph_b * 0.5, 42.6, 1.35, ph_b, 1.65, 0.22)
        B.add_mesh("obsidian_ashlar", make_lathe([(0.75, 0.0), (0.45, 2.4), (0.04, 5.2)], segs=4), (bx_p, 6.0 + ph_b, 42.6), rot_y=0.785)
    for by_c in (15.5, 29.0, 42.6):
        B.add_box("obsidian_ashlar", 0.0, by_c, 42.7, 36.5, 0.95, 1.2, 0.24)
        B.add_box("gold_metal", 0.0, by_c + 0.50, 42.5, 36.6, 0.16, 1.3, 0.5)
    # Sculpted pointed Gothic stone portal frame surrounding the double doors
    add_pointed_arch_rib(B, "obsidian_ashlar", [-3.1, 6.0, 42.8], [3.1, 6.0, 42.8], 14.4, thickness=0.95)
    add_pointed_arch_rib(B, "gold_metal", [-2.75, 6.0, 43.0], [2.75, 6.0, 43.0], 13.9, thickness=0.35)
    # Towering Central Cathedral Gable Roof Crown (z=44..116)
    gable_h = 18.0
    for gz0, gz1 in [(43.5, 116.5)]:
        # Sloped left & right steep cathedral slate roof planes
        B.add_quad("slate_roof", [-16.0, 43.0, gz0], [0.0, 43.0 + gable_h, gz0], [0.0, 43.0 + gable_h, gz1], [-16.0, 43.0, gz1], (0,0),(3,0),(3,9),(0,9))
        B.add_quad("slate_roof", [0.0, 43.0 + gable_h, gz0], [16.0, 43.0, gz0], [16.0, 43.0, gz1], [0.0, 43.0 + gable_h, gz1], (0,0),(3,0),(3,9),(0,9))
    # Front triangular gable stonework + 10-Meter Stained Glass Rose Window!
    B.add("obsidian_ashlar",
          [[-16.0, 43.0, 43.4], [16.0, 43.0, 43.4], [0.0, 61.0, 43.4]],
          [[0, 0, -1]] * 3, [[0, 0], [4, 0], [2, 2.5]], [[0, 2, 1]])
    # Giant Glowing Rose Window mounted proudly on Front Facade (0, 26.5, 42.75)
    r_win = 5.4
    rw_p, rw_n, rw_uv, rw_t = [[0.0, 26.5, 42.72]], [[0, 0, -1]], [[0.5, 0.5]], []
    for k in range(33):
        a = 2 * math.pi * k / 32.0
        rw_p.append([r_win * math.cos(a), 26.5 + r_win * math.sin(a), 42.72])
        rw_n.append([0, 0, -1])
        rw_uv.append([0.5 + 0.49 * math.cos(a), 0.5 + 0.49 * math.sin(a)])
        if k > 0:
            rw_t.append([0, k, k + 1])
    B.add("stained_glass_rose", rw_p, rw_n, rw_uv, rw_t)
    # Sculpted stone & gold frame ring around rose window
    ring_rw = [[(r_win + 0.25) * math.cos(a), 26.5 + (r_win + 0.25) * math.sin(a), 42.68] for a in np.linspace(0, 2 * math.pi, 33)]
    B.add_mesh("obsidian_ashlar", make_tube(ring_rw, [0.42] * len(ring_rw), segs=8))
    B.add_mesh("gold_metal", make_tube([[p[0], p[1], 42.50] for p in ring_rw], [0.14] * len(ring_rw), segs=6))

    # COLOSSAL CATHEDRAL SPIRES (Impossibly Enormous FFXIII/FFXIV + Castlevania Scale!)
    # Twin Frontal Cathedral Towers (86 m tall!)
    add_cathedral_spire(B, -19.5, 4.0, 47.0, radius=5.6, body_h=52.0, spire_h=34.0, crystal_ribs=True, segs=8)
    add_cathedral_spire(B,  19.5, 4.0, 47.0, radius=5.6, body_h=52.0, spire_h=34.0, crystal_ribs=True, segs=8)
    # Flanking Grand Wing Towers (72 m tall!)
    add_cathedral_spire(B, -31.0, 4.0, 62.0, radius=4.8, body_h=44.0, spire_h=28.0, crystal_ribs=False, segs=8)
    add_cathedral_spire(B,  31.0, 4.0, 62.0, radius=4.8, body_h=44.0, spire_h=28.0, crystal_ribs=False, segs=8)
    add_cathedral_spire(B, -24.0, 4.0, 108.0, radius=5.2, body_h=48.0, spire_h=32.0, crystal_ribs=True, segs=8)
    add_cathedral_spire(B,  24.0, 4.0, 108.0, radius=5.2, body_h=48.0, spire_h=32.0, crystal_ribs=True, segs=8)
    # IMPOSING CENTRAL CRYSTAL-GOTHIC CITADEL SPIRE (128 m TALL — visible from riverbank, plaza, balcony & roof!)
    add_cathedral_spire(B, 0.0, 22.0, 86.0, radius=9.2, body_h=62.0, spire_h=44.0, crystal_ribs=True, segs=12)
    # Twin Rooftop Framing Spires flanking Zone 8 rooftop terrace (x=±18, z=146)
    add_cathedral_spire(B, -18.5, 10.0, 146.0, radius=4.5, body_h=42.0, spire_h=26.0, crystal_ribs=True, segs=8)
    add_cathedral_spire(B,  18.5, 10.0, 146.0, radius=4.5, body_h=42.0, spire_h=26.0, crystal_ribs=True, segs=8)

    # Side palace wings connecting towers
    for sx_w in (-26.5, 26.5):
        B.add_box("palace_facade", sx_w, 22.0, 76.0, 10.0, 36.0, 56.0, 0.065)
        B.add_box("slate_roof", sx_w, 42.5, 76.0, 11.4, 5.5, 58.0, 0.12)

    # 12 Sweeping Gothic Flying Buttresses leaping along Palace flanks & Rooftop Parapet!
    for fz_b in (56.0, 70.0, 84.0, 98.0, 138.0, 150.0):
        yb_f = 6.0 if fz_b < 120.0 else 12.0
        yt_f = 34.0 if fz_b < 120.0 else 30.0
        add_flying_buttress(B, -20.5, yb_f, fz_b, -13.5, yt_f)
        add_flying_buttress(B,  20.5, yb_f, fz_b,  13.5, yt_f)

    # =========================================================================
    # 6. ZONE 4 & 5: BAROQUE GRAND FOYER & CANDLELIT BANQUET DINING HALL (z=44..103, y=6.0)
    # =========================================================================
    # Polished dark marble interior floor (z=44..97.5, width 26 m)
    B.add_box("courtyard_marble", 0.0, 5.75, 70.75, 26.4, 0.50, 53.5, 0.28)
    # Lush MBSE crimson-and-gold brocade central runner carpet
    B.add_quad("crimson_carpet", [-3.3, 6.015, 44.2], [3.3, 6.015, 44.2], [3.3, 6.015, 97.2], [-3.3, 6.015, 97.2],
               (0, 0), (1, 0), (1, 8.2), (0, 8.2))
    # Interior Cathedral Side Walls with Glowing Tall Lancet Windows (x=±13.0)
    B.add_box("palace_facade", -13.4, 6.0 + 10.5, 73.5, 1.0, 21.0, 60.0, 0.085)
    B.add_box("palace_facade",  13.4, 6.0 + 10.5, 73.5, 1.0, 21.0, 60.0, 0.085)
    # Vaulted dark stone ceiling deck at y=22.5 (well above camera!) + sculpted pointed vault ribs!
    B.add_box("obsidian_ashlar", 0.0, 22.8, 79.0, 28.0, 1.0, 72.0, 0.16)
    for col_z in range(49, 101, 8):
        add_gothic_column(B, -9.8, 6.0, col_z, 12.6, radius=0.52)
        add_gothic_column(B,  9.8, 6.0, col_z, 12.6, radius=0.52)
        add_pointed_arch_rib(B, "obsidian_ashlar", [-9.8, 17.8, col_z], [9.8, 17.8, col_z], 22.2, thickness=0.68)
        add_pointed_arch_rib(B, "gold_metal", [-9.6, 17.7, col_z], [9.6, 17.7, col_z], 21.95, thickness=0.18)

    # 4 Colossal Hanging Gilded Crystal Chandeliers along the Grand Foyer & Dining Nave!
    for ch_z in (54.0, 71.0, 83.0, 94.0):
        add_chandelier(B, 0.0, 15.8, ch_z, flames, radius=2.7)

    # Two Monumental 26-Meter Banquet Dining Tables (East x=+5.6, West x=-5.6, z=68..94, top y=6.86)
    cand_mesh = build_candelabra()
    goblet_prof = [(0.001, 0.0), (0.045, 0.0), (0.010, 0.018), (0.009, 0.095), (0.052, 0.13), (0.048, 0.20), (0.042, 0.20)]
    goblet_m = make_lathe(goblet_prof, segs=12)
    plate_m = make_lathe([(0.001, 0.0), (0.14, 0.005), (0.17, 0.022), (0.15, 0.024), (0.001, 0.008)], segs=14)

    for tx in (DINING_TABLE_W[0], DINING_TABLE_E[0]):
        # Dark carved ebony table frame + crimson-gold draped tablecloth top
        B.add_box("obsidian_ashlar", tx, 6.0 + 0.40, 81.0, 1.85, 0.80, 24.8, 0.4)
        B.add_box("velvet_curtain", tx, 6.0 + DINING_TABLE_H - 0.05, 81.0, 2.08, 0.10, 25.2, 0.35)
        # Side velvet table skirt drapes
        B.add_box("velvet_curtain", tx - 1.03, 6.0 + 0.54, 81.0, 0.04, 0.62, 25.2, 0.35)
        B.add_box("velvet_curtain", tx + 1.03, 6.0 + 0.54, 81.0, 0.04, 0.62, 25.2, 0.35)
        # Gold runner stripe along table center
        B.add_quad("crimson_carpet", [tx - 0.42, 6.87, 68.5], [tx + 0.42, 6.87, 68.5],
                   [tx + 0.42, 6.87, 93.5], [tx - 0.42, 6.87, 93.5], (0,0),(1,0),(1,8),(0,8))
        # High-back Gothic dining chairs lining outer & inner edges (leave clearance near hero wine spot x=+4.15, z=79.5!)
        for cz_ch in range(70, 93, 2):
            for side_ch in (-1.35, 1.35):
                if tx > 0 and side_ch < 0 and 77 <= cz_ch <= 83:
                    continue  # Clean choreography space for Meiko's wine pour & candle CU!
                B.add_box("obsidian_ashlar", tx + side_ch, 6.24, cz_ch, 0.52, 0.48, 0.52, 0.8)
                B.add_box("velvet_curtain", tx + side_ch, 6.50, cz_ch, 0.48, 0.08, 0.48, 0.9)
                bx_c = tx + side_ch + (0.24 if side_ch > 0 else -0.24)
                B.add_box("obsidian_ashlar", bx_c, 6.95, cz_ch, 0.09, 1.02, 0.50, 0.8)
                B.add_box("gold_metal", bx_c, 7.48, cz_ch, 0.11, 0.08, 0.54, 0.9)
        # Place settings (gilded platters + goblets) & 5 ornate 3-arm gilded candelabras per table!
        for pz_t in range(70, 93, 3):
            B.add_mesh("gold_metal", plate_m, (tx - 0.58, 6.87, pz_t))
            B.add_mesh("gold_metal", plate_m, (tx + 0.58, 6.87, pz_t))
            B.add_mesh("gold_metal", goblet_m, (tx - 0.35, 6.87, pz_t + 0.35))
            B.add_mesh("gold_metal", goblet_m, (tx + 0.35, 6.87, pz_t - 0.35))
        for cz_cnd in (71.5, 76.0, 80.5, 85.5, 90.5):
            # Hero candelabra at East table z=80.5 slightly closer to center edge for dramatic candlelight glow!
            cx_cnd = tx - 0.35 if (tx > 0 and abs(cz_cnd - 80.5) < 1.0) else tx
            B.add_mesh("gold_metal", cand_mesh["metal"], (cx_cnd, 6.87, cz_cnd), rot_y=math.pi * 0.5)
            B.add_mesh("ivory_wax", cand_mesh["wax"], (cx_cnd, 6.87, cz_cnd), rot_y=math.pi * 0.5)
            for fo in cand_mesh["flame_offsets"]:
                # Rotated 90 deg around Y
                flames.append({"pos": [cx_cnd + fo[2], 6.87 + fo[1], cz_cnd - fo[0]], "size": 0.22, "kind": "candle"})

    # Rear Grand Marble Staircase climbing from Dining Hall (z=97, y=6.0) -> Sunset Curtain Gallery (z=103, y=9.5)
    for s in range(12):
        sz0 = 97.0 + 6.0 * (s / 12.0); sz1 = 97.0 + 6.0 * ((s + 1) / 12.0)
        sy = 6.0 + 3.5 * ((s + 1) / 12.0)
        B.add_box("obsidian_ashlar", 0.0, 6.0 + (sy - 6.0) * 0.5, 0.5 * (sz0 + sz1), 10.4, sy - 6.0, (sz1 - sz0) + 0.05, 0.35)
        B.add_quad("crimson_carpet", [-3.0, sy + 0.015, sz0], [3.0, sy + 0.015, sz0],
                   [3.0, sy + 0.015, sz1], [-3.0, sy + 0.015, sz1], (0, s * 0.2), (1, s * 0.2), (1, (s + 1) * 0.2), (0, (s + 1) * 0.2))
    add_balustrade_run(B, (-5.1, 97.2), (-5.1, 102.8), ground_height, post_step=2.5)
    add_balustrade_run(B, ( 5.1, 97.2), ( 5.1, 102.8), ground_height, post_step=2.5)

    # =========================================================================
    # 7. ZONE 6: CATHEDRAL SUNSET WINDOW & VELVET CURTAINS GALLERY (z=103..116, y=9.5)
    # =========================================================================
    B.add_box("courtyard_marble", 0.0, 9.25, 109.5, 24.0, 0.50, 13.5, 0.28)
    B.add_quad("crimson_carpet", [-3.0, 9.515, 103.0], [3.0, 9.515, 103.0], [3.0, 9.515, 115.8], [-3.0, 9.515, 115.8],
               (0, 0), (1, 0), (1, 2.2), (0, 2.2))
    # Rear sunset wall at z=116.0 with MASSIVE open cathedral window/balcony archway (x=-5.2..+5.2, y=9.5..18.5)!
    B.add_box("palace_facade", -9.4, 9.5 + 7.0, 116.0, 8.4, 14.0, 1.4, 0.09)
    B.add_box("palace_facade",  9.4, 9.5 + 7.0, 116.0, 8.4, 14.0, 1.4, 0.09)
    B.add_box("palace_facade",  0.0, 20.6, 116.0, 11.2, 4.4, 1.4, 0.09)
    add_pointed_arch_rib(B, "obsidian_ashlar", [-5.4, 9.5, 115.8], [5.4, 9.5, 115.8], 19.2, thickness=0.80)
    # Heavy Gilded Curtain Rod spanning above window at z=115.1, y=18.2
    B.add_mesh("gold_metal", make_tube([[-6.2, 18.2, CURTAIN_Z], [6.2, 18.2, CURTAIN_Z]], [0.11, 0.11], segs=10))
    for cx_f in (-6.35, 6.35):
        B.add_mesh("gold_metal", make_lathe([(0.02, -0.22), (0.20, 0.0), (0.02, 0.22)], segs=10), (cx_f, 18.2, CURTAIN_Z))
    # Gallery columns & warm chandelier
    add_gothic_column(B, -7.2, 9.5, 108.5, 10.5, radius=0.45)
    add_gothic_column(B,  7.2, 9.5, 108.5, 10.5, radius=0.45)
    add_chandelier(B, 0.0, 16.5, 109.0, flames, radius=2.1)

    # =========================================================================
    # 8. ZONE 7: GRAND OVERLOOK BALCONY TERRACE (z=116..130, y=9.5)
    # =========================================================================
    B.add_box("courtyard_marble", 0.0, 9.15, 123.5, 22.0, 0.70, 15.0, 0.24)
    # Sculpted supporting under-corbels & arches beneath the cantilevered terrace
    B.add_box("obsidian_ashlar", 0.0, 4.5, 123.5, 21.0, 8.6, 14.0, 0.16)
    add_balustrade_run(B, (-10.6, 116.5), (-10.6, 130.5), lambda x, z: 9.5, post_step=2.6)
    add_balustrade_run(B, ( 10.6, 116.5), ( 10.6, 130.5), lambda x, z: 9.5, post_step=2.6)
    # Unobstructed panoramic north balustrade across Grand Overlook Balcony (gap on west for stair!)
    add_balustrade_run(B, (-5.8, 130.5), (10.6, 130.5), lambda x, z: 9.5, post_step=2.7)
    # Corner Gothic flame braziers & twilight lamps illuminating balcony edge
    for bx_t, bz_t in [(-5.4, 129.6), (9.5, 129.4), (-9.5, 118.5), (9.5, 118.5)]:
        add_iron_brazier(B, bx_t, 9.5, bz_t, flames)

    # Monumental West-Flank Rooftop Access Stairway (x=-10.4..-5.8, z=130..136, y=9.5->15.0)
    for s in range(14):
        sz0 = 130.0 + 6.0 * (s / 14.0); sz1 = 130.0 + 6.0 * ((s + 1) / 14.0)
        sy = 9.5 + 5.5 * ((s + 1) / 14.0)
        B.add_box("obsidian_ashlar", -8.1, 9.5 + (sy - 9.5) * 0.5, 0.5 * (sz0 + sz1), 4.6, sy - 9.5, (sz1 - sz0) + 0.05, 0.35)
        B.add_quad("crimson_carpet", [-9.5, sy + 0.015, sz0], [-6.7, sy + 0.015, sz0],
                   [-6.7, sy + 0.015, sz1], [-9.5, sy + 0.015, sz1], (0, s * 0.2), (1, s * 0.2), (1, (s + 1) * 0.2), (0, (s + 1) * 0.2))
    add_balustrade_run(B, (-10.3, 130.2), (-10.3, 135.8), ground_height, post_step=2.4)
    add_balustrade_run(B, ( -5.9, 130.2), ( -5.9, 135.8), ground_height, post_step=2.4)

    # =========================================================================
    # 9. ZONE 8: PALACE ROOFLINE & HIGH SPIRE PARAPET FINALE (z=136..158, y=15.0)
    # =========================================================================
    B.add_box("courtyard_marble", 0.0, 14.65, 146.5, 22.0, 0.70, 21.0, 0.24)
    # Sculpted open Gothic vaulted piers beneath Zone 8 rooftop (instead of a solid wall blocking Zone 7 vista!)
    for px_r in (-9.6, -3.2, 3.2, 9.6):
        for pz_r in (137.0, 146.5, 155.8):
            B.add_box("obsidian_ashlar", px_r, 7.1, pz_r, 1.5, 14.4, 1.5, 0.22)
        add_pointed_arch_rib(B, "obsidian_ashlar", [px_r, 9.5, 137.0], [px_r, 9.5, 146.5], 14.2, thickness=0.75)
        add_pointed_arch_rib(B, "obsidian_ashlar", [px_r, 9.5, 146.5], [px_r, 9.5, 155.8], 14.2, thickness=0.75)
    for pz_r in (137.0, 155.8):
        for xa, xb in [(-9.6, -3.2), (-3.2, 3.2), (3.2, 9.6)]:
            add_pointed_arch_rib(B, "obsidian_ashlar", [xa, 9.5, pz_r], [xb, 9.5, pz_r], 14.2, thickness=0.75)
    # Push Zone 8 rooftop deck gracefully further north (z=136..158) with stepped south overhang so Zone 7 view looks past its piers!
    # Steep Gothic cathedral slate gable roofs rising dramatically beside the rooftop parapet!
    for sx_r in (-14.5, 14.5):
        B.add_box("slate_roof", sx_r, 17.5, 145.0, 6.2, 6.0, 24.0, 0.16)
    # Perimeter Gothic stone parapet around the sunset rooftop deck
    add_balustrade_run(B, (-10.6, 136.4), (-10.6, 156.5), lambda x, z: 15.0, post_step=2.8)
    add_balustrade_run(B, ( 10.6, 136.4), ( 10.6, 156.5), lambda x, z: 15.0, post_step=2.8)
    add_balustrade_run(B, (-10.6, 156.5), ( 10.6, 156.5), lambda x, z: 15.0, post_step=2.8)
    # 4 Gothic rooftop pinnacle lanterns + braziers framing the sunset horizon!
    for rx_l, rz_l in [(-9.5, 139.0), (9.5, 139.0), (-9.5, 154.5), (9.5, 154.5)]:
        add_gothic_lamp_post(B, rx_l, 15.0, rz_l, flames, scale=1.2)
    add_iron_brazier(B, -5.2, 15.0, 155.2, flames)
    add_iron_brazier(B,  5.2, 15.0, 155.2, flames)

    # =========================================================================
    # 10. DISTANT OPEN-WORLD SCENERY (Far Citadels, 12-Arch Aqueduct & Jagged Mountains)
    # =========================================================================
    # Far-away Gothic-FFXIV Cliffside Citadels (never visited, atmospheric aerial depth!)
    distant_citadels = [
        (-135.0, 8.0, 195.0, 1.35),
        ( 148.0, 12.0, 210.0, 1.45),
        ( -45.0, 18.0, 285.0, 1.65),
        (  62.0, 16.0, 275.0, 1.55),
        (-168.0, 4.0,  25.0, 1.15),
        ( 175.0, 6.0,  15.0, 1.20),
    ]
    for dcx, dcy, dcz, dsc in distant_citadels:
        B.add_box("obsidian_ashlar", dcx, dcy - 14.0, dcz, 28.0 * dsc, 32.0, 24.0 * dsc, 0.05)
        add_cathedral_spire(B, dcx, dcy, dcz, 6.2 * dsc, 44.0 * dsc, 34.0 * dsc, crystal_ribs=True, segs=6)
        add_cathedral_spire(B, dcx - 11.0 * dsc, dcy - 2.0, dcz + 5.0 * dsc, 3.6 * dsc, 30.0 * dsc, 22.0 * dsc, crystal_ribs=False, segs=6)
        add_cathedral_spire(B, dcx + 11.0 * dsc, dcy - 2.0, dcz - 4.0 * dsc, 3.8 * dsc, 32.0 * dsc, 24.0 * dsc, crystal_ribs=False, segs=6)

    # Monumental 10-Arch Distant Gothic Aqueduct spanning western valley (-125..-65, z=-45..+95)
    aq_x = -92.0
    B.add_box("obsidian_ashlar", aq_x, 22.0, 20.0, 4.5, 4.0, 136.0, 0.08)
    for k in range(11):
        az_p = -45.0 + k * 13.0
        B.add_box("obsidian_ashlar", aq_x, 8.0, az_p, 4.8, 28.0, 2.8, 0.08)
        if k < 10:
            add_pointed_arch_rib(B, "obsidian_ashlar", [aq_x, 12.0, az_p + 1.2], [aq_x, 12.0, az_p + 11.8], 20.2, thickness=1.8)

    # Distant Jagged Dark-Fantasy Mountain Ring encircling the entire horizon (r=330..410 m)
    n_mtn = 72
    m_pos, m_uv, m_tri = [], [], []
    rng_m = np.random.default_rng(777)
    heights = [38.0 + 48.0 * abs(math.sin(k * 0.42)) + rng_m.uniform(0.0, 28.0) for k in range(n_mtn)]
    # Leave a dramatic sculpted sunset valley dip near +Z (k around n_mtn//4) so the setting sun gleams clearly!
    for k in range(n_mtn + 1):
        ang = 2.0 * math.pi * (k % n_mtn) / n_mtn
        # Dip height slightly in northern sunset vista (+Z => sin(ang) ~ 1)
        valley_dip = 1.0 - 0.58 * max(0.0, math.sin(ang)) ** 3.0
        r_m = 365.0 + 28.0 * math.sin(ang * 5.0)
        mh = heights[k % n_mtn] * valley_dip
        mx, mz = r_m * math.cos(ang), 40.0 + r_m * math.sin(ang)
        m_pos.append([mx, -22.0, mz])
        m_pos.append([mx, mh, mz])
        m_uv.append([k * 0.5, 0.0]); m_uv.append([k * 0.5, 1.0])
    for k in range(n_mtn):
        a = k * 2
        m_tri.extend([[a, a + 1, a + 2], [a + 1, a + 3, a + 2]])
    m_pos = np.array(m_pos, np.float32); m_uv = np.array(m_uv, np.float32); m_tri = np.array(m_tri, np.uint32)
    B.add("obsidian_ashlar", m_pos, _compute_smooth_normals(m_pos, m_tri), m_uv, m_tri)

    # =========================================================================
    # 11. INTERACTIVE ANIMATED WORLD MESHES (Double Doors & Velvet Curtains)
    # =========================================================================
    def build_door_leaf(side):
        """side=-1 -> left leaf hinged at x=0 extending +DOOR_HALF_W; side=+1 -> right leaf extending -DOOR_HALF_W."""
        db = MeshBatcher()
        w = DOOR_HALF_W
        cx = (w * 0.5) if side < 0 else (-w * 0.5)
        db.add_box("carved_door", cx, DOOR_H * 0.5, 0.0, w - 0.04, DOOR_H, 0.24, uv_scale=1.0 / w)
        # Sculpted heavy gilded door pull handle ring at height 1.18 m
        hx = (w - 0.42) if side < 0 else (-w + 0.42)
        for zf in (-0.16, 0.16):
            r_pts = [[hx + 0.12 * math.cos(a), 1.18 + 0.12 * math.sin(a), zf] for a in np.linspace(0, 2 * math.pi, 17)]
            db.add_mesh("gold_metal", make_tube(r_pts, [0.022] * len(r_pts), segs=6))
        return db.finalize()

    def build_curtain_panel():
        """Unit sculpted pleated velvet curtain panel (x in [0..1], y in [0..1] -> scaled smoothly on X as it gathers!)."""
        nu, nv = 28, 12
        pos, uv, tris = [], [], []
        for iv in range(nv + 1):
            v = iv / nv  # 0=top rod, 1=floor hem
            y = 1.0 - v
            # Bottom flare + deep dramatic vertical velvet pleats
            flare = 1.0 + 0.06 * (v ** 1.6)
            for iu in range(nu + 1):
                u = iu / nu
                pleat_z = 0.24 * math.sin(u * math.pi * 11.0) * (0.45 + 0.55 * v)
                pos.append([u * flare, y, pleat_z])
                uv.append([u, v])
        st = nu + 1
        for iv in range(nv):
            for iu in range(nu):
                a = iv * st + iu
                tris.extend([[a, a + st, a + 1], [a + 1, a + st, a + st + 1]])
        pos = np.array(pos, np.float32); uv = np.array(uv, np.float32); tris = np.array(tris, np.uint32)
        nrm = _compute_smooth_normals(pos, tris)
        return (pos, nrm, _compute_tangents(pos, nrm, uv, tris), uv, tris)

    static_meshes = B.finalize()
    world_data = {
        "static": static_meshes,
        "door_left": build_door_leaf(-1),
        "door_right": build_door_leaf(+1),
        "curtain_panel": build_curtain_panel(),
        "flames": flames,
    }
    os.makedirs(os.path.dirname(WORLD_CACHE), exist_ok=True)
    with open(WORLD_CACHE, "wb") as f:
        pickle.dump(world_data, f)

    tot_tris = sum(len(m[4]) for m in static_meshes.values())
    print(f"World sculpted & cached! {len(static_meshes)} materials, {tot_tris:,} static tris, {len(flames)} dynamic flames/lamps.")
    for k, m in static_meshes.items():
        print(f"  {k:20s}: {len(m[0]):6d} verts, {len(m[4]):6d} tris")
    return world_data


if __name__ == "__main__":
    build_world(force=True)
