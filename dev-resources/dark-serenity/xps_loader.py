"""
Fast XPS (meiko.mesh.ascii) parser & binary cache generator for Dark Serenity.
Extracts all 214 bones and all 36 core visible mesh parts (skipping hidden '-' overlays
and duplicate rg=26/27 MatCap reflection shells, since our GLSL PBR engine computes real
specular/Fresnel environment reflections without z-fighting).
Computes per-vertex tangents for high-precision tangent-space normal mapping.
"""
import os, pickle
import numpy as np

MEIKO_DIR = "/tmp/work/meiko"
ASCII_PATH = os.path.join(MEIKO_DIR, "meiko.mesh.ascii")
CACHE_PATH = "/tmp/work/cache/meiko_parsed.pkl"

def parse_meiko(force=False):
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
        bone_pos[i] = [float(x) for x in lines[idx + 2].split()[:3]]
        idx += 3

    nm = int(lines[idx]); idx += 1
    parts = []
    all_y_min = 1e9
    all_y_max = -1e9

    for m in range(nm):
        mname = lines[idx]; idx += 1
        uv_layers = int(lines[idx]); idx += 1
        ntex = int(lines[idx]); idx += 1
        texs = []
        for _ in range(ntex):
            texs.append(os.path.basename(lines[idx].replace("\\", "/")))
            idx += 2  # texture filename + uv layer index

        nv = int(lines[idx]); idx += 1
        pos = np.zeros((nv, 3), dtype=np.float32)
        nrm = np.zeros((nv, 3), dtype=np.float32)
        uv = np.zeros((nv, 2), dtype=np.float32)
        bidx = np.zeros((nv, 4), dtype=np.int32)
        bwgt = np.zeros((nv, 4), dtype=np.float32)

        for v in range(nv):
            pos[v] = [float(x) for x in lines[idx].split()[:3]]; idx += 1
            nrm[v] = [float(x) for x in lines[idx].split()[:3]]; idx += 1
            idx += 1  # vertex rgba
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
        if rest.startswith("-"):
            continue  # Hidden optional expression part
        if rg in (26, 27):
            continue  # Duplicate MatCap reflection shell (replaced by real GLSL PBR env specular)

        # Normalize normals & bone weights
        nl = np.linalg.norm(nrm, axis=1, keepdims=True)
        nrm = np.where(nl > 1e-6, nrm / np.maximum(nl, 1e-6), np.array([0, 1, 0], dtype=np.float32))
        ws = bwgt.sum(axis=1, keepdims=True)
        bwgt = np.where(ws > 1e-6, bwgt / np.maximum(ws, 1e-6), np.array([1, 0, 0, 0], dtype=np.float32))

        # Compute vertex tangents (for normal mapping)
        tan = np.zeros((nv, 3), dtype=np.float32)
        p0 = pos[tris[:, 0]]; p1 = pos[tris[:, 1]]; p2 = pos[tris[:, 2]]
        u0 = uv[tris[:, 0]]; u1 = uv[tris[:, 1]]; u2 = uv[tris[:, 2]]
        e1 = p1 - p0; e2 = p2 - p0
        du1 = u1[:, 0] - u0[:, 0]; dv1 = u1[:, 1] - u0[:, 1]
        du2 = u2[:, 0] - u0[:, 0]; dv2 = u2[:, 1] - u0[:, 1]
        det = du1 * dv2 - du2 * dv1
        inv_det = np.where(np.abs(det) > 1e-8, 1.0 / np.where(np.abs(det) > 1e-8, det, 1.0), 0.0)
        tvec = (e1 * dv2[:, None] - e2 * dv1[:, None]) * inv_det[:, None]
        np.add.at(tan, tris[:, 0], tvec)
        np.add.at(tan, tris[:, 1], tvec)
        np.add.at(tan, tris[:, 2], tvec)
        # Gram-Schmidt orthogonalize
        tan = tan - nrm * (tan * nrm).sum(axis=1, keepdims=True)
        tl = np.linalg.norm(tan, axis=1, keepdims=True)
        fallback = np.cross(nrm, np.array([0, 0, 1], dtype=np.float32))
        fl = np.linalg.norm(fallback, axis=1, keepdims=True)
        fallback = np.where(fl > 1e-4, fallback / np.maximum(fl, 1e-4), np.array([1, 0, 0], dtype=np.float32))
        tan = np.where(tl > 1e-5, tan / np.maximum(tl, 1e-5), fallback)

        # Classify material type for tuned anime-cinematic PBR shading
        ln = mname.lower()
        is_alpha_blend = (rg in (21, 25))
        is_skin = ("face" in ln) or ("body" in ln)
        is_eye = ("eyes1" in ln) or ("eyedet" in ln)
        is_hair = ("hair" in ln)
        is_metal = ("metal" in ln) or ("crown" in ln)
        is_leather = ("shirt" in ln) or ("boots" in ln) or ("gloves" in ln) or ("belt" in ln) or ("cuff" in ln)

        all_y_min = min(all_y_min, float(pos[:, 1].min()))
        all_y_max = max(all_y_max, float(pos[:, 1].max()))

        # XPS render group texture slot order:
        # rg 21: [diffuse]
        # rg 24/25: [diffuse, lightmap(AO), normal, specular]
        diff_tex = texs[0] if len(texs) > 0 else None
        lm_tex = texs[1] if len(texs) > 1 else None
        nrm_tex = texs[2] if len(texs) > 2 else None
        spec_tex = texs[3] if len(texs) > 3 else None

        parts.append({
            "name": mname,
            "rg": rg,
            "pos": pos,
            "nrm": nrm,
            "tan": tan,
            "uv": uv,
            "bidx": bidx,
            "bwgt": bwgt,
            "tris": tris,
            "diff_tex": diff_tex,
            "lm_tex": lm_tex,
            "nrm_tex": nrm_tex,
            "spec_tex": spec_tex,
            "alpha_blend": is_alpha_blend,
            "mat_type": (
                "eye" if is_eye else
                "skin" if is_skin else
                "hair" if is_hair else
                "metal" if is_metal else
                "leather" if is_leather else "cloth"
            ),
        })

    data = {
        "bone_names": bone_names,
        "bone_index": {n: i for i, n in enumerate(bone_names)},
        "bone_parents": bone_parents,
        "bone_pos": bone_pos,
        "parts": parts,
        "y_min": all_y_min,
        "y_max": all_y_max,
    }
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    with open(CACHE_PATH, "wb") as f:
        pickle.dump(data, f, protocol=4)
    tot_v = sum(len(p["pos"]) for p in parts)
    tot_t = sum(len(p["tris"]) for p in parts)
    print(f"Parsed Meiko XPS -> {CACHE_PATH}: {nb} bones, {len(parts)} visible parts, {tot_v} verts, {tot_t} tris, Y=[{all_y_min:.4f}, {all_y_max:.4f}]")
    return data

if __name__ == "__main__":
    parse_meiko(force=True)
