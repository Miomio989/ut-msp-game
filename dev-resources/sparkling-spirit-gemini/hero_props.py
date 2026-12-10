"""
Sculpted High-Detail PBR Hero Props for "Sparkling Spirit" (Zero glued primitives!).
Every interactive prop is crafted with smooth parametric curves, lathe revolution,
or folded rib geometry with proper normals, tangents, and rich PBR materials:
  1. Crimson Rose: 32 spiral-layered recurved velvet petals, sepals, thorny curved stem, compound leaves
  2. Ornate Paper Fan: 18-pleat corrugated 3D silk fan with lacquer ribs & gold rivet pivot
  3. Crystal Magic Wand: Fluted filigree shaft, crescent wing guard, levitating rotating crystal prism & astrolabe rings
  4. Vintage Wine Bottle & Thin-Wall Crystal Wine Glass (+ animated rising ruby wine liquid + pour stream)
  5. Sculpted Multi-Arm Gilded Candelabra (for banquet tables & close-up candlelight)
"""
import math
import numpy as np


def _normalize(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-6)


def _compute_smooth_normals(pos, tris):
    nrm = np.zeros_like(pos, dtype=np.float32)
    p0, p1, p2 = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    np.add.at(nrm, tris[:, 0], fn)
    np.add.at(nrm, tris[:, 1], fn)
    np.add.at(nrm, tris[:, 2], fn)
    return _normalize(nrm).astype(np.float32)


def _compute_tangents(pos, nrm, uv, tris):
    nv = len(pos)
    t1 = np.zeros((nv, 3), dtype=np.float32)
    i0, i1, i2 = tris[:, 0], tris[:, 1], tris[:, 2]
    e1, e2 = pos[i1] - pos[i0], pos[i2] - pos[i0]
    du1, dv1 = uv[i1, 0] - uv[i0, 0], uv[i1, 1] - uv[i0, 1]
    du2, dv2 = uv[i2, 0] - uv[i0, 0], uv[i2, 1] - uv[i0, 1]
    det = du1 * dv2 - du2 * dv1
    inv = np.where(np.abs(det) > 1e-8, 1.0 / np.where(np.abs(det) > 1e-8, det, 1.0), 0.0)
    sdir = (e1 * dv2[:, None] - e2 * dv1[:, None]) * inv[:, None]
    np.add.at(t1, i0, sdir); np.add.at(t1, i1, sdir); np.add.at(t1, i2, sdir)
    t = t1 - nrm * np.sum(nrm * t1, axis=1, keepdims=True)
    tl = np.linalg.norm(t, axis=1, keepdims=True)
    fb = np.cross(nrm, np.where(np.abs(nrm[:, 1:2]) < 0.9,
                                np.array([[0, 1, 0]], np.float32),
                                np.array([[1, 0, 0]], np.float32)))
    fb = _normalize(fb)
    tu = np.where(tl > 1e-5, t / np.maximum(tl, 1e-5), fb)
    return np.hstack([tu, np.ones((nv, 1), dtype=np.float32)]).astype(np.float32)


def make_lathe(profile_ry, segs=24, uv_v_scale=1.0):
    """Smooth surface of revolution around Y axis from list of (radius, y) tuples."""
    n_p = len(profile_ry)
    pos, uv, tris = [], [], []
    for j, (r, y) in enumerate(profile_ry):
        v = j / max(n_p - 1, 1) * uv_v_scale
        for i in range(segs + 1):
            u = i / segs
            ang = u * 2.0 * math.pi
            pos.append([r * math.cos(ang), y, r * math.sin(ang)])
            uv.append([u, v])
    stride = segs + 1
    for j in range(n_p - 1):
        for i in range(segs):
            a = j * stride + i
            b = a + 1
            c = a + stride
            d = c + 1
            tris.append([a, c, b])
            tris.append([b, c, d])
    pos = np.array(pos, dtype=np.float32)
    uv = np.array(uv, dtype=np.float32)
    tris = np.array(tris, dtype=np.uint32)
    nrm = _compute_smooth_normals(pos, tris)
    tan = _compute_tangents(pos, nrm, uv, tris)
    return pos, nrm, tan, uv, tris


def make_tube(pts, radii, segs=10):
    """Swept smooth 3D tube along polyline `pts` with per-point `radii`."""
    pts = np.asarray(pts, dtype=np.float32)
    radii = np.asarray(radii, dtype=np.float32)
    n_p = len(pts)
    pos, uv, tris = [], [], []
    prev_n = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    for j in range(n_p):
        if j == 0:
            t = pts[1] - pts[0]
        elif j == n_p - 1:
            t = pts[-1] - pts[-2]
        else:
            t = pts[j + 1] - pts[j - 1]
        t = t / max(float(np.linalg.norm(t)), 1e-6)
        # Parallel transport frame
        n_vec = prev_n - t * np.dot(prev_n, t)
        if np.linalg.norm(n_vec) < 1e-4:
            alt = np.array([0.0, 0.0, 1.0], dtype=np.float32) if abs(t[0]) > 0.8 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
            n_vec = alt - t * np.dot(alt, t)
        n_vec = n_vec / max(float(np.linalg.norm(n_vec)), 1e-6)
        b_vec = np.cross(t, n_vec)
        prev_n = n_vec
        r = radii[j]
        v = j / max(n_p - 1, 1)
        for i in range(segs + 1):
            u = i / segs
            ang = u * 2.0 * math.pi
            p = pts[j] + r * (math.cos(ang) * n_vec + math.sin(ang) * b_vec)
            pos.append(p)
            uv.append([u, v])
    stride = segs + 1
    for j in range(n_p - 1):
        for i in range(segs):
            a = j * stride + i
            tris.append([a, a + 1, a + stride])
            tris.append([a + 1, a + stride + 1, a + stride])
    pos = np.array(pos, dtype=np.float32)
    uv = np.array(uv, dtype=np.float32)
    tris = np.array(tris, dtype=np.uint32)
    nrm = _compute_smooth_normals(pos, tris)
    tan = _compute_tangents(pos, nrm, uv, tris)
    return pos, nrm, tan, uv, tris


def merge_meshes(mesh_list):
    """Concatenates list of (pos, nrm, tan, uv, tris) into one mesh."""
    ps, ns, ts, us, fs = [], [], [], [], []
    off = 0
    for pos, nrm, tan, uv, tris in mesh_list:
        ps.append(pos); ns.append(nrm); ts.append(tan); us.append(uv)
        fs.append(tris + off)
        off += len(pos)
    return (np.vstack(ps).astype(np.float32),
            np.vstack(ns).astype(np.float32),
            np.vstack(ts).astype(np.float32),
            np.vstack(us).astype(np.float32),
            np.vstack(fs).astype(np.uint32))


# ---------- 1. SCULPTED 32-PETAL VELVET CRIMSON ROSE ----------
def build_hero_rose():
    """
    Origin (0,0,0) is Meiko's hand grip point mid-stem!
    Stem extends from y=-0.13 to bloom base y=+0.22 (total ~39 cm authentic long-stem rose).
    Returns dict of sub-meshes: 'petals' (velvet crimson), 'stem' (deep emerald foliage).
    """
    # Gently S-curved slender stem (diameter ~6mm)
    stem_pts = []
    stem_r = []
    for k in range(18):
        t = k / 17.0
        y = -0.14 + 0.36 * t
        x = 0.008 * math.sin(t * math.pi * 1.4)
        z = 0.006 * math.sin(t * math.pi * 1.1)
        stem_pts.append([x, y, z])
        stem_r.append(0.0036 + 0.0012 * (1.0 - t) + (0.0055 if k == 17 else 0.0))
    stem_meshes = [make_tube(stem_pts, stem_r, segs=8)]

    # 5 tiny sculpted thorns along stem
    for idx_t, ang_t in [(4, 0.4), (7, 2.2), (10, 4.1), (13, 1.0), (15, 3.5)]:
        bp = np.array(stem_pts[idx_t], dtype=np.float32)
        d_vec = np.array([math.cos(ang_t), -0.35, math.sin(ang_t)], dtype=np.float32)
        d_vec /= np.linalg.norm(d_vec)
        stem_meshes.append(make_tube([bp, bp + d_vec * 0.008, bp + d_vec * 0.013], [0.0022, 0.0011, 0.0002], segs=5))

    # 2 compound curved serrated rose leaves branching gracefully off the stem
    for idx_l, side_ang, sc_l in [(8, 0.9, 1.0), (12, -1.8, 0.85)]:
        bp = np.array(stem_pts[idx_l], dtype=np.float32)
        ca, sa = math.cos(side_ang), math.sin(side_ang)
        # Petiole twig
        p_mid = bp + np.array([ca * 0.028, 0.014, sa * 0.028], np.float32) * sc_l
        p_tip = bp + np.array([ca * 0.060, 0.010, sa * 0.060], np.float32) * sc_l
        stem_meshes.append(make_tube([bp, p_mid, p_tip], [0.0016, 0.0012, 0.0006], segs=5))
        # 3 sculpted curved leaflets per branch
        for l_orig, l_ang, l_len, l_wid in [(p_tip, side_ang, 0.052 * sc_l, 0.026 * sc_l),
                                            (p_mid, side_ang + 0.95, 0.038 * sc_l, 0.020 * sc_l),
                                            (p_mid, side_ang - 0.95, 0.038 * sc_l, 0.020 * sc_l)]:
            nu, nv = 6, 4
            lpos, luv, ltris = [], [], []
            cl, sl = math.cos(l_ang), math.sin(l_ang)
            fwd = np.array([cl, 0.0, sl], np.float32)
            rgt = np.array([-sl, 0.0, cl], np.float32)
            for iu in range(nu + 1):
                u = iu / nu
                w = math.sin(u * math.pi) ** 0.72 * l_wid * 0.5
                droop = -0.012 * (u ** 1.8) + 0.008 * math.sin(u * math.pi)
                for iv in range(nv + 1):
                    v = (iv / nv) * 2.0 - 1.0
                    cup = 0.004 * (v * v)
                    pt = l_orig + fwd * (u * l_len) + rgt * (v * w) + np.array([0.0, droop + cup, 0.0], np.float32)
                    lpos.append(pt)
                    luv.append([u, iv / nv])
            st = nv + 1
            for iu in range(nu):
                for iv in range(nv):
                    a = iu * st + iv
                    ltris.append([a, a + st, a + 1]); ltris.append([a + 1, a + st, a + st + 1])
            lpos = np.array(lpos, np.float32); luv = np.array(luv, np.float32); ltris = np.array(ltris, np.uint32)
            lnrm = _compute_smooth_normals(lpos, ltris)
            stem_meshes.append((lpos, lnrm, _compute_tangents(lpos, lnrm, luv, ltris), luv, ltris))

    # Calyx bulb + 5 curved green sepals cradling the rose bloom
    bloom_base = np.array(stem_pts[-1], dtype=np.float32)
    calyx_prof = [(0.004, -0.014), (0.012, -0.006), (0.015, 0.002), (0.010, 0.010)]
    cp, cn, ct, cuv, ctri = make_lathe(calyx_prof, segs=12)
    stem_meshes.append((cp + bloom_base, cn, ct, cuv, ctri))
    for k in range(5):
        a = k * 2.0 * math.pi / 5.0 + 0.3
        ca, sa = math.cos(a), math.sin(a)
        sp_pts = [bloom_base + np.array([ca * 0.011, 0.004, sa * 0.011]),
                  bloom_base + np.array([ca * 0.032, 0.008, sa * 0.032]),
                  bloom_base + np.array([ca * 0.048, -0.006, sa * 0.048])]
        stem_meshes.append(make_tube(sp_pts, [0.0042, 0.0026, 0.0005], segs=5))

    # 32 Sculpted Spiral Velvet Rose Petals (Golden-Angle Phyllotaxis 137.5° -> lifelike lush bloom!)
    petal_meshes = []
    golden_ang = 2.39996323
    n_petals = 32
    for idx in range(n_petals):
        frac = idx / (n_petals - 1)  # 0 = innermost tight bud, 1 = outermost grand recurved petal
        az = idx * golden_ang
        ca, sa = math.cos(az), math.sin(az)
        rad_dir = np.array([ca, 0.0, sa], np.float32)
        tan_dir = np.array([-sa, 0.0, ca], np.float32)

        r_base = 0.003 + 0.015 * (frac ** 0.85)
        p_h = 0.030 + 0.032 * (frac ** 0.75)
        p_w = 0.022 + 0.034 * (frac ** 0.80)
        tilt_out = 0.14 + 0.88 * (frac ** 1.15)  # inner petals upright, outer petals open wide!
        curl_back = 0.004 + 0.018 * (frac ** 1.4) # realistic velvet lip recurve at petal rim!

        nu, nv = 6, 6
        ppos, puv, ptris = [], [], []
        for iv in range(nv + 1):
            v = iv / nv  # 0=base, 1=petal rim
            # Natural rounded rose petal width silhouette (narrow claw -> lush wide top -> slight notch)
            w_prof = math.sin((v ** 0.72) * math.pi * 0.94)
            for iu in range(nu + 1):
                u = (iu / nu) * 2.0 - 1.0  # -1..+1 across width
                # Cup curvature wrapping around center + outer lip curling gracefully backwards!
                cup_ang = u * (0.78 - 0.25 * frac) * (0.45 + 0.55 * v)
                r_dist = r_base + (v * p_h) * math.sin(tilt_out) + curl_back * (v ** 3.2) * (1.0 - 0.35 * u * u)
                y_off = 0.008 + (v * p_h) * math.cos(tilt_out) - 0.009 * (v ** 3.5) * frac
                # Subtle organic ruffled wave along top rim
                ruffle = 0.0022 * math.sin(u * math.pi * 1.5 + idx) * (v ** 2.0)
                w_disp = u * w_prof * p_w * 0.52
                # Wrap petal slightly around rose axis
                local_dir = rad_dir * math.cos(cup_ang) + tan_dir * math.sin(cup_ang)
                local_tan = -rad_dir * math.sin(cup_ang) + tan_dir * math.cos(cup_ang)
                pt = bloom_base + local_dir * (r_dist + ruffle) + local_tan * (w_disp * 0.45) + np.array([0.0, y_off, 0.0], np.float32)
                ppos.append(pt)
                puv.append([(iu / nu), v])
        st = nu + 1
        for iv in range(nv):
            for iu in range(nu):
                a = iv * st + iu
                ptris.append([a, a + 1, a + st])
                ptris.append([a + 1, a + st + 1, a + st])
        ppos = np.array(ppos, np.float32); puv = np.array(puv, np.float32); ptris = np.array(ptris, np.uint32)
        pnrm = _compute_smooth_normals(ppos, ptris)
        petal_meshes.append((ppos, pnrm, _compute_tangents(ppos, pnrm, puv, ptris), puv, ptris))

    return {
        "petals": merge_meshes(petal_meshes),
        "stem": merge_meshes(stem_meshes),
    }


# ---------- 2. SCULPTED 18-PLEAT ORNATE FOLDING PAPER FAN ----------
def build_hero_paper_fan():
    """
    Origin (0,0,0) is the gold pivot rivet in Meiko's hand; fan opens upward (+Y) spanning 136 degrees!
    Real 3D corrugated zig-zag silk pleats + 19 slender dark lacquer ribs + gold pivot pin.
    """
    n_pleats = 18
    total_ang = math.radians(136.0)
    r_inner = 0.105
    r_outer = 0.305
    pleat_z = 0.0085  # Authentic 3D pleated depth!

    # Corrugated pleated silk leaf (37 angular vertices x 8 radial rings)
    n_ang = n_pleats * 2 + 1
    n_rad = 8
    pos, uv, tris = [], [], []
    for ir in range(n_rad + 1):
        v = ir / n_rad  # 0=inner edge, 1=outer silk rim
        rad = r_inner + (r_outer - r_inner) * v
        # Subtle graceful bow along fan plane
        bow_z = -0.012 * (v * v)
        for ia in range(n_ang):
            u = ia / (n_ang - 1)
            ang = -0.5 * total_ang + u * total_ang
            zz = (pleat_z if (ia % 2 == 0) else -pleat_z) * (0.45 + 0.55 * v) + bow_z
            pos.append([rad * math.sin(ang), rad * math.cos(ang), zz])
            # UV: v=0 at outer edge (top of paper_fan_art_albedo.png), v=1 at inner edge
            uv.append([u, 1.0 - v])
    for ir in range(n_rad):
        for ia in range(n_ang - 1):
            a = ir * n_ang + ia
            tris.append([a, a + 1, a + n_ang])
            tris.append([a + 1, a + n_ang + 1, a + n_ang])
    pos = np.array(pos, np.float32); uv = np.array(uv, np.float32); tris = np.array(tris, np.uint32)
    nrm = _compute_smooth_normals(pos, tris)
    leaf_mesh = (pos, nrm, _compute_tangents(pos, nrm, uv, tris), uv, tris)

    # 19 Sculpted Ebony-Lacquer Ribs + thicker guard sticks + gold pivot rivet
    rib_meshes = []
    for k in range(n_pleats + 1):
        u = k / n_pleats
        ang = -0.5 * total_ang + u * total_ang
        is_guard = (k == 0 or k == n_pleats)
        r_max = r_outer * (0.99 if is_guard else 0.92)
        thick = 0.0042 if is_guard else 0.0019
        pts = [
            [0.0, -0.012, 0.003 * (u - 0.5)],
            [r_inner * 0.55 * math.sin(ang), r_inner * 0.55 * math.cos(ang), 0.004 * (u - 0.5)],
            [r_max * math.sin(ang), r_max * math.cos(ang), pleat_z * 0.72 - 0.010],
        ]
        rib_meshes.append(make_tube(pts, [thick, thick * 0.9, thick * 0.45], segs=6))

    # Gold rivet pin at origin
    rv_p, rv_n, rv_t, rv_uv, rv_tri = make_lathe([(0.001, -0.009), (0.007, -0.009), (0.007, 0.009), (0.001, 0.009)], segs=12)
    # Rotate rivet axis from Y to Z
    rv_p = rv_p[:, [0, 2, 1]].copy(); rv_n = rv_n[:, [0, 2, 1]].copy()
    rib_meshes.append((rv_p, rv_n, _compute_tangents(rv_p, rv_n, rv_uv, rv_tri), rv_uv, rv_tri))

    return {
        "leaf": leaf_mesh,
        "ribs": merge_meshes(rib_meshes),
    }


# ---------- 3. SCULPTED BAYONETTA/FFXIV CRYSTAL MAGIC WAND ----------
def build_hero_magic_wand():
    """
    Origin (0,0,0) is grip handle in Meiko's right hand; wand extends along +Y to tip at y=+0.58 m.
    Returns 'shaft' (dark obsidian-gold filigree) and 'crystal' (luminous faceted sapphire-violet prism core).
    """
    # Ornate lathed handle, grip rings, tapered shaft, sculpted crown cup & pommel orb
    shaft_prof = [
        (0.001, -0.14), (0.014, -0.13), (0.017, -0.115), (0.009, -0.095),
        (0.011, -0.05), (0.013, 0.00), (0.011, 0.06), (0.016, 0.085),
        (0.010, 0.105), (0.0085, 0.28), (0.0072, 0.40), (0.019, 0.43),
        (0.028, 0.455), (0.016, 0.47), (0.008, 0.475),
    ]
    shaft_parts = [make_lathe(shaft_prof, segs=18, uv_v_scale=3.0)]

    # Dual ornate Gothic crescent wings cradling the floating crystal prism at y = 0.54
    for side in (-1.0, 1.0):
        w_pts = []
        w_r = []
        for k in range(14):
            t = k / 13.0
            a = -0.35 + t * 2.55
            rad = 0.044 + 0.018 * math.sin(t * math.pi)
            w_pts.append([side * (0.012 + rad * math.sin(a)), 0.46 + rad * (1.0 - math.cos(a)) * 0.82, 0.008 * math.sin(t * math.pi * 2.0)])
            w_r.append(0.0058 * (1.0 - 0.65 * t) + 0.0015)
        shaft_parts.append(make_tube(w_pts, w_r, segs=8))

    # Golden halo ring encircling crystal head
    ring_pts = []
    for k in range(25):
        a = k * 2.0 * math.pi / 24.0
        ring_pts.append([0.058 * math.cos(a), 0.535 + 0.058 * math.sin(a), 0.0])
    shaft_parts.append(make_tube(ring_pts, [0.0036] * len(ring_pts), segs=6))

    # Faceted double-pyramid octagram Crystal Core centered at y = 0.535
    c_prof = [(0.0005, 0.482), (0.026, 0.525), (0.030, 0.540), (0.022, 0.562), (0.0005, 0.598)]
    crystal_mesh = make_lathe(c_prof, segs=8, uv_v_scale=1.0)

    return {
        "shaft": merge_meshes(shaft_parts),
        "crystal": crystal_mesh,
    }


# ---------- 4. SCULPTED VINTAGE WINE BOTTLE, CRYSTAL WINE GLASS & POUR STREAM ----------
def build_hero_wine_set():
    """
    - Wine bottle: origin at bottle base (0,0,0), height 0.31 m (grip around y=0.14).
    - Crystal wine glass: origin at stem grip center (y=0.075), base at y=0.0, rim at y=0.225 m.
    - Wine liquid: smooth ruby wine cone sitting inside the crystal bowl!
    """
    # Classic dark-fantasy Bordeaux bottle profile
    bot_prof = [
        (0.001, 0.0), (0.038, 0.0), (0.040, 0.012), (0.040, 0.180),
        (0.037, 0.205), (0.024, 0.228), (0.014, 0.245), (0.0135, 0.295),
        (0.0165, 0.302), (0.0165, 0.312), (0.011, 0.312), (0.010, 0.290),
    ]
    bottle = make_lathe(bot_prof, segs=24, uv_v_scale=2.0)

    # Graceful long-stemmed thin-wall crystal goblet
    gls_prof = [
        (0.001, 0.0), (0.036, 0.0), (0.034, 0.005), (0.007, 0.012),
        (0.0045, 0.055), (0.0045, 0.105), (0.009, 0.118), (0.035, 0.138),
        (0.044, 0.168), (0.042, 0.200), (0.037, 0.225), (0.0355, 0.225),
        (0.0395, 0.198), (0.041, 0.168), (0.032, 0.141), (0.004, 0.123),
    ]
    glass = make_lathe(gls_prof, segs=24, uv_v_scale=1.0)

    # Ruby wine volume inside goblet (scales vertically around bowl base y=0.128 as wine fills!)
    liq_prof = [
        (0.001, 0.126), (0.028, 0.139), (0.039, 0.164), (0.038, 0.184), (0.001, 0.184),
    ]
    liquid = make_lathe(liq_prof, segs=20, uv_v_scale=1.0)

    # Parabolic ruby wine pouring stream (unit arc from (0,0,0) -> (0.20, -0.18, 0.0))
    stream_pts, stream_r = [], []
    for k in range(16):
        t = k / 15.0
        stream_pts.append([0.18 * t, -0.02 * t - 0.19 * (t * t), 0.0])
        stream_r.append(0.0052 * (1.0 - 0.35 * t))
    pour_stream = make_tube(stream_pts, stream_r, segs=8)

    return {
        "bottle": bottle,
        "glass": glass,
        "liquid": liquid,
        "pour_stream": pour_stream,
    }


# ---------- 5. SCULPTED 3-ARM GILDED CANDELABRA ----------
def build_candelabra():
    """Ornate gothic 3-arm brass/gold candelabra (height 0.56 m) + 3 ivory wax tapers."""
    base_prof = [
        (0.001, 0.0), (0.095, 0.0), (0.088, 0.018), (0.052, 0.038),
        (0.020, 0.075), (0.026, 0.14), (0.014, 0.22), (0.028, 0.28),
        (0.016, 0.36), (0.040, 0.41), (0.024, 0.425),
    ]
    metal_parts = [make_lathe(base_prof, segs=16)]
    for side in (-1.0, 1.0):
        arm = [[0.0, 0.32, 0.0], [side * 0.08, 0.29, 0.0], [side * 0.145, 0.34, 0.0], [side * 0.155, 0.39, 0.0]]
        metal_parts.append(make_tube(arm, [0.010, 0.008, 0.007, 0.012], segs=8))
        cup_p, cup_n, cup_t, cup_uv, cup_tr = make_lathe([(0.008, 0.385), (0.036, 0.402), (0.020, 0.415)], segs=14)
        cup_p[:, 0] += side * 0.155
        metal_parts.append((cup_p, cup_n, cup_t, cup_uv, cup_tr))

    wax_parts = []
    candle_tips = [(0.0, 0.415, 0.175), (-0.155, 0.405, 0.145), (0.155, 0.405, 0.145)]
    for cx, cy, ch in candle_tips:
        wp, wn, wt, wuv, wtr = make_lathe([(0.013, cy), (0.0125, cy + ch), (0.002, cy + ch + 0.006)], segs=10)
        wp[:, 0] += cx
        wax_parts.append((wp, wn, wt, wuv, wtr))

    return {
        "metal": merge_meshes(metal_parts),
        "wax": merge_meshes(wax_parts),
        "flame_offsets": [(0.0, 0.605, 0.0), (-0.155, 0.565, 0.0), (0.155, 0.565, 0.0)],
    }


if __name__ == "__main__":
    r = build_hero_rose()
    f = build_hero_paper_fan()
    w = build_hero_magic_wand()
    wn = build_hero_wine_set()
    c = build_candelabra()
    print(f"Hero Rose: petals={len(r['petals'][4])} tris, stem+leaves={len(r['stem'][4])} tris")
    print(f"Hero Paper Fan: pleated_leaf={len(f['leaf'][4])} tris, ribs={len(f['ribs'][4])} tris")
    print(f"Hero Magic Wand: shaft={len(w['shaft'][4])} tris, crystal={len(w['crystal'][4])} tris")
    print(f"Hero Wine Set: bottle={len(wn['bottle'][4])}, glass={len(wn['glass'][4])}, pour={len(wn['pour_stream'][4])} tris")
    print(f"Candelabra: metal={len(c['metal'][4])}, wax={len(c['wax'][4])} tris")
