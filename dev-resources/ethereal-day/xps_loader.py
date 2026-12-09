"""
XNALara / XPS (.mesh.ascii & .pose) loader with tangent-space computation,
render-group material pairing (including Reflection/Environment map merging),
and fast NumPy disk caching for multi-worker rendering.
"""
import os
import re
import math
import pickle
import numpy as np


def parse_pose_file(path):
    """Parse XNALara .pose file into {bone_name: (rx, ry, rz, tx, ty, tz, sx, sy, sz)}."""
    pose = {}
    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        for line in f:
            line = line.strip()
            if not line or ':' not in line:
                continue
            name, vals = line.split(':', 1)
            name = name.strip()
            parts = [float(x) for x in vals.strip().split()]
            if len(parts) >= 9:
                pose[name] = tuple(parts[:9])
            elif len(parts) >= 6:
                pose[name] = tuple(parts[:6]) + (1.0, 1.0, 1.0)
            elif len(parts) >= 3:
                pose[name] = tuple(parts[:3]) + (0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
    return pose


def euler_xyz_to_mat3(rx_deg, ry_deg, rz_deg):
    """XNALara rotation matrix: Ry * Rx * Rz (verified against Future Tone pose)."""
    rx = math.radians(rx_deg)
    ry = math.radians(ry_deg)
    rz = math.radians(rz_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    return Ry @ Rx @ Rz


def compute_tangents(positions, normals, uvs, indices):
    """Compute per-vertex orthogonalized tangent (xyz) + handedness (w)."""
    n_verts = len(positions)
    tan1 = np.zeros((n_verts, 3), dtype=np.float32)
    tan2 = np.zeros((n_verts, 3), dtype=np.float32)

    i0 = indices[:, 0]
    i1 = indices[:, 1]
    i2 = indices[:, 2]

    p0 = positions[i0]
    p1 = positions[i1]
    p2 = positions[i2]
    uv0 = uvs[i0]
    uv1 = uvs[i1]
    uv2 = uvs[i2]

    e1 = p1 - p0
    e2 = p2 - p0
    du1 = uv1[:, 0] - uv0[:, 0]
    dv1 = uv1[:, 1] - uv0[:, 1]
    du2 = uv2[:, 0] - uv0[:, 0]
    dv2 = uv2[:, 1] - uv0[:, 1]

    det = du1 * dv2 - du2 * dv1
    inv_det = np.where(np.abs(det) > 1e-8, 1.0 / np.where(np.abs(det) > 1e-8, det, 1.0), 0.0)

    sdir = (e1 * dv2[:, None] - e2 * dv1[:, None]) * inv_det[:, None]
    tdir = (e2 * du1[:, None] - e1 * du2[:, None]) * inv_det[:, None]

    np.add.at(tan1, i0, sdir)
    np.add.at(tan1, i1, sdir)
    np.add.at(tan1, i2, sdir)
    np.add.at(tan2, i0, tdir)
    np.add.at(tan2, i1, tdir)
    np.add.at(tan2, i2, tdir)

    # Gram-Schmidt orthogonalize
    n_dot_t = np.sum(normals * tan1, axis=1, keepdims=True)
    t_ortho = tan1 - normals * n_dot_t
    t_len = np.linalg.norm(t_ortho, axis=1, keepdims=True)
    # Fallback tangent when UV degenerate
    fallback = np.zeros_like(normals)
    fallback[:, 0] = 1.0
    alt = np.cross(normals, np.array([[0.0, 1.0, 0.0]], dtype=np.float32))
    alt_len = np.linalg.norm(alt, axis=1, keepdims=True)
    fallback = np.where(alt_len > 1e-4, alt / np.maximum(alt_len, 1e-6), fallback)
    t_unit = np.where(t_len > 1e-6, t_ortho / np.maximum(t_len, 1e-6), fallback)

    cross_nt = np.cross(normals, t_unit)
    w = np.where(np.sum(cross_nt * tan2, axis=1) < 0.0, -1.0, 1.0).astype(np.float32)
    return np.concatenate([t_unit, w[:, None]], axis=1).astype(np.float32)


def classify_mesh(name, texs):
    """Determine render group, default visibility, alpha mode, and material category."""
    m = re.match(r'^(\d+)_(.*)$', name)
    rg = int(m.group(1)) if m else 24
    rest = m.group(2) if m else name

    # Optional item flags: '+' visible by default, '-' hidden by default
    is_optional_hidden = rest.startswith('-')
    is_reflection_layer = rg in (26, 27)

    # Alpha handling: RG 21 and 25 are alpha-blended / alpha-tested
    alpha_mode = 'opaque'
    if rg == 21:
        alpha_mode = 'blend'
    elif rg == 25:
        alpha_mode = 'cutout_blend'
    elif rg in (26, 27):
        alpha_mode = 'reflection'

    # Material semantic class for tailored PBR shading
    t0 = texs[0].lower() if texs else ''
    nl = name.lower()
    if 'face' in t0 or 'body' in t0:
        mat_type = 'skin'
    elif 'hair' in t0:
        mat_type = 'hair'
    elif 'eye_diffuse' in t0:
        mat_type = 'eye'
    elif 'eyedetail' in t0:
        mat_type = 'eye_detail'
    elif 'mouth' in t0:
        mat_type = 'mouth'
    elif 'metal' in t0 or 'crown' in nl:
        mat_type = 'metal'
    elif 'lashes' in t0 or 'eyebrows' in t0 or 'folds' in t0:
        mat_type = 'face_alpha'
    elif 'feathers' in t0:
        mat_type = 'feathers'
    elif 'stockings' in t0:
        mat_type = 'stockings'
    elif 'shirt' in t0 or 'boots' in t0 or 'gloves' in t0 or 'cuffs' in t0 or 'belt' in t0:
        mat_type = 'gloss_leather'
    elif 'skirt1' in t0 or 'frills' in t0:
        mat_type = 'gloss_fabric'
    else:
        mat_type = 'fabric'

    # Parse specular exponent parameter from XNALara name e.g. _0.6_0_0
    spec_power = 0.6
    parts = name.split('_')
    if len(parts) >= 4:
        try:
            spec_power = float(parts[-3])
        except ValueError:
            pass

    return {
        'rg': rg,
        'default_visible': (not is_optional_hidden) and (not is_reflection_layer),
        'is_optional_hidden': is_optional_hidden,
        'is_reflection_layer': is_reflection_layer,
        'alpha_mode': alpha_mode,
        'mat_type': mat_type,
        'spec_power': spec_power,
    }


def load_xps_model(ascii_path, cache_path='/tmp/meiko_parsed_v2.pkl'):
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, 'rb') as f:
            return pickle.load(f)

    with open(ascii_path, 'r', encoding='utf-8', errors='replace') as f:
        lines = [l.strip() for l in f]

    idx = 0
    num_bones = int(lines[idx].split()[0]); idx += 1
    bone_names = []
    bone_parents = np.zeros(num_bones, dtype=np.int32)
    bone_rest_pos = np.zeros((num_bones, 3), dtype=np.float32)

    for b in range(num_bones):
        bone_names.append(lines[idx]); idx += 1
        bone_parents[b] = int(lines[idx]); idx += 1
        bone_rest_pos[b] = [float(x) for x in lines[idx].split()[:3]]; idx += 1

    # Local rest offsets from parent
    bone_local_offset = bone_rest_pos.copy()
    for b in range(num_bones):
        p = bone_parents[b]
        if p >= 0:
            bone_local_offset[b] = bone_rest_pos[b] - bone_rest_pos[p]

    num_meshes = int(lines[idx].split()[0]); idx += 1
    raw_meshes = []

    for m in range(num_meshes):
        mname = lines[idx]; idx += 1
        uv_layers = int(lines[idx].split()[0]); idx += 1
        num_tex = int(lines[idx].split()[0]); idx += 1
        texs = []
        for _ in range(num_tex):
            tname = lines[idx]; idx += 1
            idx += 1  # uv layer index
            texs.append(tname)

        num_verts = int(lines[idx].split()[0]); idx += 1
        pos = np.zeros((num_verts, 3), dtype=np.float32)
        nrm = np.zeros((num_verts, 3), dtype=np.float32)
        uv = np.zeros((num_verts, 2), dtype=np.float32)
        b_idx = np.zeros((num_verts, 4), dtype=np.int32)
        b_wgt = np.zeros((num_verts, 4), dtype=np.float32)

        for v in range(num_verts):
            pos[v] = [float(x) for x in lines[idx].split()[:3]]; idx += 1
            n = [float(x) for x in lines[idx].split()[:3]]; idx += 1
            nlen = math.sqrt(n[0]*n[0] + n[1]*n[1] + n[2]*n[2])
            if nlen > 1e-8:
                nrm[v] = (n[0]/nlen, n[1]/nlen, n[2]/nlen)
            else:
                nrm[v] = (0.0, 1.0, 0.0)
            idx += 1  # rgba
            uv_vals = [float(x) for x in lines[idx].split()[:2]]
            uv[v] = uv_vals
            idx += uv_layers
            bi = [int(x) for x in lines[idx].split()]; idx += 1
            bw = [float(x) for x in lines[idx].split()]; idx += 1
            k = min(4, len(bi), len(bw))
            for j in range(k):
                b_idx[v, j] = bi[j]
                b_wgt[v, j] = bw[j]
            ws = float(np.sum(b_wgt[v]))
            if ws > 1e-6:
                b_wgt[v] /= ws
            else:
                b_wgt[v, 0] = 1.0

        num_tris = int(lines[idx].split()[0]); idx += 1
        tris = np.zeros((num_tris, 3), dtype=np.uint32)
        for t in range(num_tris):
            tris[t] = [int(x) for x in lines[idx].split()[:3]]; idx += 1

        meta = classify_mesh(mname, texs)
        tangents = compute_tangents(pos, nrm, uv, tris) if num_tris > 0 else np.zeros((num_verts, 4), dtype=np.float32)

        # Resolve reflection texture pairing from diffuse texture stem
        diffuse_tex = texs[0] if len(texs) >= 1 else None
        lightmap_tex = texs[1] if (meta['rg'] in (24, 25) and len(texs) >= 2) else None
        normal_tex = texs[2] if (meta['rg'] in (24, 25) and len(texs) >= 3) else None
        spec_tex = texs[3] if (meta['rg'] in (24, 25) and len(texs) >= 4) else None

        refl_tex = None
        env_tex = None
        if diffuse_tex and meta['rg'] in (24, 25):
            stem = diffuse_tex.replace('_diffuse.png', '')
            cand_refl = stem + '_reflection.png'
            asset_dir = os.path.dirname(ascii_path)
            if os.path.exists(os.path.join(asset_dir, cand_refl)):
                refl_tex = cand_refl
                env_tex = 'meiko_environment.png'
            elif 'hair' in diffuse_tex:
                env_tex = 'meiko_hair_environment.png'
            elif 'eye_diffuse' in diffuse_tex:
                env_tex = 'meiko_eye_environment.png'

        raw_meshes.append({
            'id': m,
            'name': mname,
            'texs': texs,
            'diffuse_tex': diffuse_tex,
            'lightmap_tex': lightmap_tex,
            'normal_tex': normal_tex,
            'spec_tex': spec_tex,
            'refl_tex': refl_tex,
            'env_tex': env_tex,
            'pos': pos,
            'nrm': nrm,
            'tan': tangents,
            'uv': uv,
            'bone_idx': b_idx,
            'bone_wgt': b_wgt,
            'indices': tris,
            **meta,
        })

    model = {
        'bone_names': bone_names,
        'bone_name_to_idx': {n: i for i, n in enumerate(bone_names)},
        'bone_parents': bone_parents,
        'bone_rest_pos': bone_rest_pos,
        'bone_local_offset': bone_local_offset,
        'meshes': raw_meshes,
    }
    if cache_path:
        with open(cache_path, 'wb') as f:
            pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)
    return model


def compute_bone_matrices(model, bone_rot_deg=None, bone_trans=None, root_world_mat=None):
    """
    Compute skinning matrices (N_bones, 4, 4) in column-major or row-major.
    Returns (skin_mats, world_pos) where skin_mats[b] transforms bind-pose vertex p -> posed vertex:
      p_posed = skin_mats[b] @ p_bind
    Using row-vector convention? No: standard math column-vector: M @ [x,y,z,1]^T.
    """
    nb = len(model['bone_names'])
    parents = model['bone_parents']
    rest_pos = model['bone_rest_pos']
    local_off = model['bone_local_offset']

    # World transforms of each bone in model space
    world_R = np.zeros((nb, 3, 3), dtype=np.float32)
    world_T = np.zeros((nb, 3), dtype=np.float32)
    eye3 = np.eye(3, dtype=np.float32)

    for b in range(nb):
        if bone_rot_deg is not None and b in bone_rot_deg:
            rx, ry, rz = bone_rot_deg[b]
            Rl = euler_xyz_to_mat3(rx, ry, rz)
        else:
            Rl = eye3

        if bone_trans is not None and b in bone_trans:
            tl = local_off[b] + np.asarray(bone_trans[b], dtype=np.float32)
        else:
            tl = local_off[b]

        p = parents[b]
        if p < 0:
            world_R[b] = Rl
            world_T[b] = tl
        else:
            world_R[b] = world_R[p] @ Rl
            world_T[b] = world_R[p] @ tl + world_T[p]

    # Build skinning matrices: M_skin[b] = M_world[b] * T(-rest_pos[b])
    skin = np.zeros((nb, 4, 4), dtype=np.float32)
    skin[:, 3, 3] = 1.0
    skin[:, :3, :3] = world_R
    # T_skin = world_T - world_R @ rest_pos
    skin[:, :3, 3] = world_T - np.einsum('bij,bj->bi', world_R, rest_pos)

    if root_world_mat is not None:
        skin = np.einsum('ij,bjk->bik', root_world_mat.astype(np.float32), skin)
        world_T_h = np.concatenate([world_T, np.ones((nb, 1), dtype=np.float32)], axis=1)
        world_T = (world_T_h @ root_world_mat.T.astype(np.float32))[:, :3]

    return skin, world_T


def pose_dict_to_indexed(model, pose_dict):
    bmap = model['bone_name_to_idx']
    rots = {}
    trans = {}
    for name, vals in pose_dict.items():
        if name in bmap:
            bi = bmap[name]
            rx, ry, rz, tx, ty, tz = vals[:6]
            if abs(rx) > 1e-5 or abs(ry) > 1e-5 or abs(rz) > 1e-5:
                rots[bi] = (rx, ry, rz)
            if abs(tx) > 1e-6 or abs(ty) > 1e-6 or abs(tz) > 1e-6:
                trans[bi] = (tx, ty, tz)
    return rots, trans
