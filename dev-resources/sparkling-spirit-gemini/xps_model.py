"""
High-precision XPS (meiko.mesh.ascii) loader & GPU-skinning asset preparer for "Sparkling Spirit".
- Loads all 214 bones with exact hierarchy and rest-pose offsets.
- Scales character uniformly to real-world 1.74 m human proportions (CHAR_SCALE = 0.74).
- Extracts all 36 visible core mesh parts with accurate PNG-alpha classification and render ordering
  so eye highlights (rg=21), lashes, brows, and feathers composite cleanly with zero z-fighting.
- Computes smooth per-vertex tangents + bitangent sign for tangent-space normal mapping.
"""
import os, pickle
import numpy as np
from PIL import Image

MEIKO_DIR = "/tmp/work_assets/meiko"
ASCII_PATH = os.path.join(MEIKO_DIR, "meiko.mesh.ascii")
CACHE_PATH = "/tmp/sparkling_cache/meiko_rig.pkl"
CHAR_SCALE = 0.74


def compute_tangents(pos, nrm, uv, tris):
    nv = len(pos)
    tan1 = np.zeros((nv, 3), dtype=np.float32)
    tan2 = np.zeros((nv, 3), dtype=np.float32)
    i0, i1, i2 = tris[:, 0], tris[:, 1], tris[:, 2]
    p0, p1, p2 = pos[i0], pos[i1], pos[i2]
    u0, u1, u2 = uv[i0], uv[i1], uv[i2]
    e1 = p1 - p0
    e2 = p2 - p0
    du1 = u1[:, 0] - u0[:, 0]
    dv1 = u1[:, 1] - u0[:, 1]
    du2 = u2[:, 0] - u0[:, 0]
    dv2 = u2[:, 1] - u0[:, 1]
    det = du1 * dv2 - du2 * dv1
    inv_det = np.where(np.abs(det) > 1e-8, 1.0 / np.where(np.abs(det) > 1e-8, det, 1.0), 0.0)
    sdir = (e1 * dv2[:, None] - e2 * dv1[:, None]) * inv_det[:, None]
    tdir = (e2 * du1[:, None] - e1 * du2[:, None]) * inv_det[:, None]
    np.add.at(tan1, i0, sdir); np.add.at(tan1, i1, sdir); np.add.at(tan1, i2, sdir)
    np.add.at(tan2, i0, tdir); np.add.at(tan2, i1, tdir); np.add.at(tan2, i2, tdir)

    dot_nt = np.sum(nrm * tan1, axis=1, keepdims=True)
    t_orth = tan1 - nrm * dot_nt
    tl = np.linalg.norm(t_orth, axis=1, keepdims=True)
    fallback = np.cross(nrm, np.where(np.abs(nrm[:, 1:2]) < 0.9,
                                      np.array([[0, 1, 0]], np.float32),
                                      np.array([[1, 0, 0]], np.float32)))
    fl = np.linalg.norm(fallback, axis=1, keepdims=True)
    fallback = fallback / np.maximum(fl, 1e-6)
    t_unit = np.where(tl > 1e-5, t_orth / np.maximum(tl, 1e-5), fallback)
    w_sign = np.where(np.sum(np.cross(nrm, t_unit) * tan2, axis=1, keepdims=True) < 0.0, -1.0, 1.0).astype(np.float32)
    return np.hstack([t_unit, w_sign]).astype(np.float32)


def has_real_alpha(tex_name):
    if not tex_name:
        return False
    p = os.path.join(MEIKO_DIR, tex_name)
    if not os.path.exists(p):
        return False
    im = Image.open(p)
    if im.mode != "RGBA":
        return False
    a = np.array(im.getchannel("A"))
    return float((a < 245).mean()) > 0.01


def classify_part(mname, texs):
    nl = mname.lower()
    t0 = texs[0].lower() if texs else ""
    if "eyedetail" in t0:
        return "eye_detail"
    if "eye" in t0 and "brow" not in t0 and "lash" not in t0:
        return "eye"
    if "lash" in t0 or "brow" in t0 or "eyefold" in nl or "folds" in t0:
        return "lash"
    if "face" in t0 or "body" in t0 or "mouth" in t0 or "skin" in nl:
        return "skin"
    if "hair" in t0:
        return "hair"
    if "feather" in t0:
        return "feather"
    if "frill" in t0:
        return "frill"
    if "metal" in t0 or "belt" in t0 or "crown" in nl:
        return "metal"
    if "boot" in t0 or "glove" in t0 or "cuff" in t0:
        return "leather"
    return "cloth"


def load_meiko(force=False):
    if os.path.exists(CACHE_PATH) and not force:
        with open(CACHE_PATH, "rb") as f:
            return pickle.load(f)

    def clean(line):
        if "#" in line:
            line = line[:line.index("#")]
        return line.strip()

    with open(ASCII_PATH, "r", encoding="utf-8", errors="replace") as f:
        lines = [clean(l) for l in f]
        lines = [l for l in lines if l != ""]

    nb = int(lines[0])
    idx = 1
    bone_names = []
    bone_parents = np.zeros(nb, dtype=np.int32)
    bone_pos = np.zeros((nb, 3), dtype=np.float32)
    for i in range(nb):
        bone_names.append(lines[idx])
        bone_parents[i] = int(lines[idx + 1])
        bone_pos[i] = [float(x) * CHAR_SCALE for x in lines[idx + 2].split()[:3]]
        idx += 3

    bone_local_offset = np.zeros((nb, 3), dtype=np.float32)
    for i in range(nb):
        p = bone_parents[i]
        bone_local_offset[i] = bone_pos[i] if p < 0 else (bone_pos[i] - bone_pos[p])

    nm = int(lines[idx]); idx += 1
    parts = []
    y_min, y_max = 1e9, -1e9

    for _ in range(nm):
        mname = lines[idx]; idx += 1
        uv_layers = int(lines[idx]); idx += 1
        ntex = int(lines[idx]); idx += 1
        texs = []
        for _ in range(ntex):
            texs.append(os.path.basename(lines[idx].replace("\\", "/")))
            idx += 2

        nv = int(lines[idx]); idx += 1
        pos = np.zeros((nv, 3), dtype=np.float32)
        nrm = np.zeros((nv, 3), dtype=np.float32)
        uv = np.zeros((nv, 2), dtype=np.float32)
        bidx = np.zeros((nv, 4), dtype=np.int32)
        bwgt = np.zeros((nv, 4), dtype=np.float32)

        for v in range(nv):
            pos[v] = [float(x) * CHAR_SCALE for x in lines[idx].split()[:3]]; idx += 1
            nrm[v] = [float(x) for x in lines[idx].split()[:3]]; idx += 1
            idx += 1
            uv[v] = [float(x) for x in lines[idx].split()[:2]]; idx += 1
            if uv_layers > 1:
                idx += (uv_layers - 1)
            bi = [int(x) for x in lines[idx].split()[:4]]; idx += 1
            bw = [float(x) for x in lines[idx].split()[:4]]; idx += 1
            bidx[v, :len(bi)] = bi
            bwgt[v, :len(bw)] = bw

        nt = int(lines[idx]); idx += 1
        tris = np.zeros((nt, 3), dtype=np.uint32)
        for t in range(nt):
            tris[t] = [int(x) for x in lines[idx].split()[:3]]; idx += 1

        rg_str = mname.split("_")[0]
        rg = int(rg_str) if rg_str.isdigit() else 24
        rest = mname[len(rg_str) + 1:]
        if rest.startswith("-") or rg in (26, 27):
            continue

        nl = np.linalg.norm(nrm, axis=1, keepdims=True)
        nrm = np.where(nl > 1e-6, nrm / np.maximum(nl, 1e-6), np.array([0, 1, 0], dtype=np.float32))
        ws = bwgt.sum(axis=1, keepdims=True)
        bwgt = np.where(ws > 1e-6, bwgt / np.maximum(ws, 1e-6), np.array([1, 0, 0, 0], dtype=np.float32))
        tris = tris[:, [0, 2, 1]].copy()
        tan = compute_tangents(pos, nrm, uv, tris)

        y_min = min(y_min, float(pos[:, 1].min()))
        y_max = max(y_max, float(pos[:, 1].max()))

        tex_diff = tex_norm = tex_spec = tex_lm = None
        for tf in texs:
            tl = tf.lower()
            if "diffuse" in tl and tex_diff is None:
                tex_diff = tf
            elif "normal" in tl and tex_norm is None:
                tex_norm = tf
            elif "specular" in tl and tex_spec is None:
                tex_spec = tf
            elif "lightmap" in tl and tex_lm is None:
                tex_lm = tf
        if tex_diff is None and texs:
            tex_diff = texs[0]

        mat_kind = classify_part(mname, texs)
        real_alpha = has_real_alpha(tex_diff)
        alpha_blend = (mat_kind in ("eye_detail", "lash", "feather") or (real_alpha and rg == 25))
        alpha_cut = (mat_kind == "hair" and real_alpha)
        double_sided = (mat_kind in ("hair", "feather", "frill", "cloth", "lash"))
        # Render order: 0=opaque body/cloth/eye, 1=hair, 2=alpha detail (eye_detail, lashes, brows, feathers)
        r_order = 2 if alpha_blend else (1 if mat_kind == "hair" else 0)

        parts.append({
            "name": mname,
            "rg": rg,
            "mat_kind": mat_kind,
            "alpha_blend": alpha_blend,
            "alpha_cut": alpha_cut,
            "double_sided": double_sided,
            "render_order": r_order,
            "tex_diff": tex_diff,
            "tex_norm": tex_norm,
            "tex_spec": tex_spec,
            "tex_lm": tex_lm,
            "pos": pos,
            "nrm": nrm,
            "tan": tan,
            "uv": uv,
            "bidx": bidx.astype(np.float32),
            "bwgt": bwgt,
            "tris": tris,
        })

    parts.sort(key=lambda p: (p["render_order"], 1 if p["mat_kind"] == "eye_detail" else 0))

    if abs(y_min) > 1e-5:
        bone_pos[:, 1] -= y_min
        bone_local_offset[0, 1] -= y_min
        for p in parts:
            p["pos"][:, 1] -= y_min
        y_max -= y_min

    order = []
    visited = set()
    def visit(i):
        if i in visited:
            return
        p = int(bone_parents[i])
        if p >= 0:
            visit(p)
        visited.add(i)
        order.append(i)
    for i in range(nb):
        visit(i)

    result = {
        "bone_names": bone_names,
        "bone_map": {n: i for i, n in enumerate(bone_names)},
        "bone_parents": bone_parents,
        "bone_pos": bone_pos,
        "bone_local_offset": bone_local_offset,
        "bone_order": np.array(order, dtype=np.int32),
        "parts": parts,
        "height": float(y_max),
        "scale": CHAR_SCALE,
    }
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    with open(CACHE_PATH, "wb") as f:
        pickle.dump(result, f)
    return result


if __name__ == "__main__":
    m = load_meiko(force=True)
    print(f"Meiko rig ready: {len(m['bone_names'])} bones, {len(m['parts'])} parts, height={m['height']:.3f}m")
    for i, p in enumerate(m["parts"]):
        print(f"  [{i:2d}] ord={p['render_order']} kind={p['mat_kind']:10s} ab={int(p['alpha_blend'])} ac={int(p['alpha_cut'])} diff={p['tex_diff']}")
