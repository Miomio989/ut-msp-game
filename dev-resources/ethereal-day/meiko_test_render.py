"""Verify MEIKO XPS loading, skinning, textures, alpha handling, and calibrated Future Tone PBR shader."""
import os
import math
import numpy as np
from PIL import Image
import moderngl

from xps_loader import load_xps_model, parse_pose_file, pose_dict_to_indexed, compute_bone_matrices


def look_at(eye, target, up=(0, 1, 0)):
    eye = np.asarray(eye, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    up = np.asarray(up, dtype=np.float32)
    f = target - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    m = np.eye(4, dtype=np.float32)
    m[0, :3] = r
    m[1, :3] = u
    m[2, :3] = -f
    m[0, 3] = -np.dot(r, eye)
    m[1, 3] = -np.dot(u, eye)
    m[2, 3] = np.dot(f, eye)
    return m


def perspective(fov_deg, aspect, near, far):
    f = 1.0 / math.tan(math.radians(fov_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


CHAR_VS = """#version 330 core
layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_nrm;
layout(location = 2) in vec4 in_tan;
layout(location = 3) in vec2 in_uv;
layout(location = 4) in ivec4 in_bidx;
layout(location = 5) in vec4 in_bwgt;

uniform mat4 u_bones[214];
uniform mat4 u_view;
uniform mat4 u_proj;

out vec3 v_world_pos;
out vec3 v_world_nrm;
out vec3 v_world_tan;
out vec3 v_world_bitan;
out vec2 v_uv;

void main() {
    mat4 skin =
        u_bones[in_bidx.x] * in_bwgt.x +
        u_bones[in_bidx.y] * in_bwgt.y +
        u_bones[in_bidx.z] * in_bwgt.z +
        u_bones[in_bidx.w] * in_bwgt.w;

    vec4 wp = skin * vec4(in_pos, 1.0);
    mat3 nmat = mat3(skin);
    vec3 N = normalize(nmat * in_nrm);
    vec3 T = normalize(nmat * in_tan.xyz);
    T = normalize(T - dot(T, N) * N);
    vec3 B = cross(N, T) * in_tan.w;

    v_world_pos = wp.xyz;
    v_world_nrm = N;
    v_world_tan = T;
    v_world_bitan = B;
    v_uv = in_uv;
    gl_Position = u_proj * u_view * wp;
}
"""

CHAR_FS = """#version 330 core
in vec3 v_world_pos;
in vec3 v_world_nrm;
in vec3 v_world_tan;
in vec3 v_world_bitan;
in vec2 v_uv;

uniform sampler2D u_diffuse;
uniform sampler2D u_lightmap;
uniform sampler2D u_normal;
uniform sampler2D u_spec;
uniform sampler2D u_refl;
uniform sampler2D u_env;

uniform int u_has_lightmap;
uniform int u_has_normal;
uniform int u_has_spec;
uniform int u_has_refl;
uniform int u_has_env;
uniform int u_mat_class; // 0=skin, 1=hair, 2=eye, 3=eye_detail, 4=metal, 5=gloss, 6=fabric, 7=face_alpha, 8=mouth, 9=feathers, 10=blush
uniform float u_alpha_cutout;
uniform float u_opacity;

uniform vec3 u_cam_pos;
uniform vec3 u_sun_dir;
uniform vec3 u_sun_color;
uniform vec3 u_sky_color;
uniform vec3 u_ground_color;

out vec4 fragColor;

vec3 srgb_to_lin(vec3 c) { return pow(max(c, vec3(0.0)), vec3(2.2)); }
vec3 aces(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
    vec4 diff_s = texture(u_diffuse, v_uv);
    float alpha = diff_s.a * u_opacity;
    if (u_alpha_cutout > 0.0 && alpha < u_alpha_cutout) discard;

    vec3 albedo = srgb_to_lin(diff_s.rgb);

    // Subtle facial blush overlay
    if (u_mat_class == 10) {
        vec3 mapped = aces(albedo * 1.1);
        fragColor = vec4(pow(mapped, vec3(1.0 / 2.2)), alpha);
        return;
    }

    if (u_has_lightmap == 1) {
        vec3 lm = srgb_to_lin(texture(u_lightmap, v_uv).rgb);
        albedo *= mix(vec3(1.0), lm, (u_mat_class == 0) ? 0.55 : 0.85);
    }

    vec3 N = normalize(v_world_nrm);
    if (!gl_FrontFacing) N = -N;
    vec3 T = normalize(v_world_tan);
    vec3 B = normalize(v_world_bitan);

    if (u_has_normal == 1 && u_mat_class != 2 && u_mat_class != 3 && u_mat_class != 7) {
        vec3 nm = texture(u_normal, v_uv).xyz * 2.0 - 1.0;
        float nstr = (u_mat_class == 0) ? 0.25 : 0.85;
        nm.xy *= nstr;
        N = normalize(T * nm.x + B * nm.y + N * max(nm.z, 0.15));
    }

    vec3 V = normalize(u_cam_pos - v_world_pos);
    vec3 L = normalize(u_sun_dir);
    vec3 H = normalize(L + V);
    // Cool back/fill light from opposite side for Future Tone 3-point sculpting
    vec3 L_fill = normalize(vec3(-L.x, 0.35, -L.z * 0.5 + 0.3));
    vec3 L_rim = normalize(vec3(-L.x * 0.8, 0.55, -L.z));

    float NdotL = dot(N, L);
    float NdotV = max(dot(N, V), 0.001);
    float NdotH = max(dot(N, H), 0.0);

    if (u_mat_class == 3) {
        vec3 mapped = aces(albedo * 1.35);
        fragColor = vec4(pow(mapped, vec3(1.0 / 2.2)), alpha);
        return;
    }

    float hemi = N.y * 0.5 + 0.5;
    vec3 ambient = mix(u_ground_color, u_sky_color, hemi);
    float fill_diff = max(dot(N, L_fill), 0.0) * 0.22;
    vec3 fill_col = vec3(0.75, 0.88, 1.05) * fill_diff;

    vec3 spec_map = (u_has_spec == 1) ? srgb_to_lin(texture(u_spec, v_uv).rgb) : vec3(0.05);
    float fres = pow(1.0 - NdotV, 3.6);
    float rim_mask = pow(1.0 - NdotV, 3.0) * clamp(dot(N, L_rim) * 0.5 + 0.6, 0.0, 1.0);

    vec3 color = vec3(0.0);

    if (u_mat_class == 0) {
        // Skin: warm peach-ivory Project DIVA Future Tone SSS glow
        float wrap = clamp((NdotL + 0.38) / 1.38, 0.0, 1.0);
        float sss = pow(clamp(1.0 - abs(NdotL - 0.1), 0.0, 1.0), 2.5) * 0.22;
        vec3 sss_tint = vec3(1.0, 0.48, 0.42) * sss;
        vec3 direct = u_sun_color * (wrap * 0.92 + sss_tint);
        float spec = pow(NdotH, 32.0) * 0.03;
        vec3 skin_tint = albedo * vec3(1.03, 0.99, 0.97);
        color = skin_tint * (ambient * 0.42 + fill_col * 0.6 + direct) + u_sun_color * spec + vec3(1.0, 0.88, 0.92) * rim_mask * 0.22 * skin_tint;
    } else if (u_mat_class == 1) {
        // Hair: RICH deep chestnut brown with crisp warm-tinted Future Tone angel-ring anisotropic highlight!
        float wrap = clamp((NdotL + 0.22) / 1.22, 0.0, 1.0);
        vec3 T_hair = normalize(B);
        vec3 T1 = normalize(T_hair + N * 0.18);
        vec3 T2 = normalize(T_hair - N * 0.12);
        float td1 = dot(T1, H);
        float td2 = dot(T2, H);
        float aniso1 = pow(sqrt(max(1.0 - td1 * td1, 0.0)), 96.0);
        float aniso2 = pow(sqrt(max(1.0 - td2 * td2, 0.0)), 36.0);
        // Scale specular proportionally so chestnut brown stays rich and saturated!
        float sm = clamp(spec_map.r * 5.0 + 0.25, 0.2, 1.2);
        vec3 spec_tint = mix(albedo * 4.5, vec3(1.0, 0.86, 0.78), 0.45);
        vec3 hair_spec = spec_tint * (aniso1 * 0.28 + aniso2 * 0.10) * sm * clamp(NdotL + 0.35, 0.0, 1.0);
        vec3 hair_rim = mix(albedo * 3.0, vec3(1.0, 0.82, 0.88), 0.5) * rim_mask * 0.20;
        color = albedo * (ambient * 0.32 + fill_col * 0.5 + u_sun_color * wrap * 1.15) + hair_spec + hair_rim;
    } else if (u_mat_class == 2) {
        // Eyes: luminous sapphire anime iris + crisp catchlights
        float wrap = clamp((NdotL + 0.50) / 1.50, 0.0, 1.0);
        float catch1 = pow(NdotH, 160.0) * 1.1;
        vec3 R = reflect(-V, N);
        vec3 env_c = (u_has_env == 1) ? srgb_to_lin(texture(u_env, R.xy * 0.5 + 0.5).rgb) * 0.12 : vec3(0.0);
        color = albedo * (ambient * 0.55 + u_sun_color * wrap * 0.85) + vec3(1.0) * catch1 + env_c;
    } else if (u_mat_class == 4) {
        // Dark chrome / polished silver metal (crown, buckles, high-heel caps)
        float diff = max(NdotL, 0.0);
        float spec = pow(NdotH, 96.0) * 1.6;
        vec3 R = reflect(-V, N);
        float sky_grad = smoothstep(-0.2, 0.65, R.y);
        vec3 env_refl = mix(vec3(0.08, 0.12, 0.22), vec3(0.75, 0.86, 1.0), sky_grad);
        color = albedo * (ambient * 0.20 + u_sun_color * diff * 0.45) + mix(albedo * 2.5, vec3(0.92, 0.95, 1.0), 0.55) * (env_refl * (0.28 + 0.65 * fres) + u_sun_color * spec);
    } else if (u_mat_class == 5) {
        // Gloss royal-blue patent/satin jacket, boots, gloves, pleated skirt1
        float diff = clamp((NdotL + 0.12) / 1.12, 0.0, 1.0);
        float spec_mask = clamp(spec_map.r * 2.5 + 0.12, 0.08, 1.0);
        float spec = pow(NdotH, 58.0) * 0.65 * spec_mask;
        vec3 refl_col = vec3(0.0);
        if (u_has_refl == 1) {
            vec4 rm = texture(u_refl, v_uv);
            vec3 R = reflect(-V, N);
            float sg = smoothstep(-0.3, 0.7, R.y);
            vec3 env_c = mix(vec3(0.08, 0.15, 0.35), vec3(0.72, 0.86, 1.0), sg);
            // Strictly Fresnel-weighted so core royal blue & jet black stay rich and saturated!
            refl_col = srgb_to_lin(rm.rgb) * env_c * (0.08 + 0.75 * fres) * (0.3 + 0.7 * rm.a);
        }
        vec3 rim_c = mix(albedo * 2.2, vec3(0.65, 0.85, 1.0), 0.55) * rim_mask * 0.24;
        color = albedo * (ambient * 0.28 + fill_col * 0.55 + u_sun_color * diff * 1.18) + u_sun_color * spec * mix(albedo * 2.2, vec3(1.0), 0.55) + refl_col + rim_c;
    } else if (u_mat_class == 7) {
        // Lashes, eyebrows, eyelid creases
        float diff = clamp((NdotL + 0.3) / 1.3, 0.0, 1.0);
        color = albedo * (ambient * 0.35 + u_sun_color * diff * 0.7);
    } else {
        // Pink frills, stockings, feathers, mouth
        float diff = clamp((NdotL + 0.18) / 1.18, 0.0, 1.0);
        float spec = pow(NdotH, 32.0) * 0.18 * (spec_map.r * 2.0 + 0.08);
        vec3 rim_c = vec3(1.0, 0.88, 0.96) * rim_mask * 0.18 * (albedo + 0.05);
        color = albedo * (ambient * 0.34 + fill_col * 0.5 + u_sun_color * diff * 1.08) + u_sun_color * spec + rim_c;
    }

    // Filmic ACES + mild vibrance boost for AAA East Asian idol aesthetic
    vec3 mapped = aces(color * 1.12);
    float luma = dot(mapped, vec3(0.2126, 0.7152, 0.0722));
    mapped = clamp(mix(vec3(luma), mapped, 1.12), 0.0, 1.0);
    vec3 srgb = pow(mapped, vec3(1.0 / 2.2));
    fragColor = vec4(srgb, alpha);
}
"""

MAT_CLASS_MAP = {
    'skin': 0, 'hair': 1, 'eye': 2, 'eye_detail': 3, 'metal': 4,
    'gloss_leather': 5, 'gloss_fabric': 5, 'fabric': 6, 'stockings': 6,
    'face_alpha': 7, 'mouth': 8, 'feathers': 9,
}


def load_tex(ctx, path, cache):
    if not path or not os.path.exists(path):
        return None
    if path in cache:
        return cache[path]
    im = Image.open(path).convert('RGBA')
    tex = ctx.texture(im.size, 4, im.tobytes())
    tex.build_mipmaps()
    tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
    tex.repeat_x = True
    tex.repeat_y = True
    cache[path] = tex
    return tex


def render_test():
    asset_dir = '/tmp/assets/meiko'
    model = load_xps_model(os.path.join(asset_dir, 'meiko.mesh.ascii'))
    pose_dict = parse_pose_file(os.path.join(asset_dir, 'meiko_pose_future_tone.pose'))

    ctx = moderngl.create_standalone_context(backend='egl')
    ctx.enable(moderngl.DEPTH_TEST | moderngl.BLEND)
    ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)

    W, H = 960, 720
    msaa_fbo = ctx.simple_framebuffer((W, H), samples=4)
    resolve_fbo = ctx.simple_framebuffer((W, H), samples=0)

    prog = ctx.program(vertex_shader=CHAR_VS, fragment_shader=CHAR_FS)
    tex_cache = {}
    white_tex = ctx.texture((2, 2), 4, bytes([255]*16))

    mesh_vaos = []
    for m in model['meshes']:
        is_blush = ('Face|Blush' in m['name'])
        if not m['default_visible'] and not is_blush:
            continue
        f_arr = np.concatenate([m['pos'], m['nrm'], m['tan'], m['uv'], m['bone_wgt']], axis=1).astype(np.float32)
        i_arr = m['bone_idx'].astype(np.int32)
        vbo_f = ctx.buffer(f_arr.tobytes())
        vbo_i = ctx.buffer(i_arr.tobytes())
        ibo = ctx.buffer(m['indices'].astype(np.uint32).tobytes())
        vao = ctx.vertex_array(
            prog,
            [
                (vbo_f, '3f 3f 4f 2f 4f', 'in_pos', 'in_nrm', 'in_tan', 'in_uv', 'in_bwgt'),
                (vbo_i, '4i', 'in_bidx'),
            ],
            index_buffer=ibo,
        )
        t_diff = load_tex(ctx, os.path.join(asset_dir, m['diffuse_tex']) if m['diffuse_tex'] else None, tex_cache)
        t_lm = load_tex(ctx, os.path.join(asset_dir, m['lightmap_tex']) if m['lightmap_tex'] else None, tex_cache)
        t_nrm = load_tex(ctx, os.path.join(asset_dir, m['normal_tex']) if m['normal_tex'] else None, tex_cache)
        t_spc = load_tex(ctx, os.path.join(asset_dir, m['spec_tex']) if m['spec_tex'] else None, tex_cache)
        t_rfl = load_tex(ctx, os.path.join(asset_dir, m['refl_tex']) if m['refl_tex'] else None, tex_cache)
        t_env = load_tex(ctx, os.path.join(asset_dir, m['env_tex']) if m['env_tex'] else None, tex_cache)
        mesh_vaos.append((m, vao, t_diff, t_lm, t_nrm, t_spc, t_rfl, t_env, is_blush))

    def draw_view(eye, target, fov, bone_mats, out_path, blush_alpha=0.0):
        msaa_fbo.use()
        ctx.clear(0.45, 0.72, 0.96, 1.0)
        view = look_at(eye, target)
        proj = perspective(fov, W / H, 0.05, 100.0)
        prog['u_view'].write(view.T.astype(np.float32).tobytes())
        prog['u_proj'].write(proj.T.astype(np.float32).tobytes())
        prog['u_bones'].write(np.transpose(bone_mats, (0, 2, 1)).astype(np.float32).tobytes())
        prog['u_cam_pos'].value = tuple(eye)
        sun_d = np.array([0.45, 0.62, 0.64], dtype=np.float32)
        sun_d /= np.linalg.norm(sun_d)
        prog['u_sun_dir'].value = tuple(sun_d)
        prog['u_sun_color'].value = (1.55, 1.44, 1.36)
        prog['u_sky_color'].value = (0.48, 0.68, 0.96)
        prog['u_ground_color'].value = (0.36, 0.30, 0.38)

        opaque = [x for x in mesh_vaos if x[0]['alpha_mode'] == 'opaque' and not x[8]]
        trans = [x for x in mesh_vaos if x[0]['alpha_mode'] != 'opaque' or x[8]]
        trans.sort(key=lambda x: 2 if x[8] else (1 if x[0]['mat_type'] == 'eye_detail' else 0))

        for group in (opaque, trans):
            for m, vao, t_diff, t_lm, t_nrm, t_spc, t_rfl, t_env, is_blush in group:
                if is_blush and blush_alpha <= 0.005:
                    continue
                (t_diff or white_tex).use(0)
                (t_lm or white_tex).use(1)
                (t_nrm or white_tex).use(2)
                (t_spc or white_tex).use(3)
                (t_rfl or white_tex).use(4)
                (t_env or white_tex).use(5)
                prog['u_diffuse'].value = 0
                prog['u_lightmap'].value = 1
                prog['u_normal'].value = 2
                prog['u_spec'].value = 3
                prog['u_refl'].value = 4
                prog['u_env'].value = 5
                prog['u_has_lightmap'].value = 1 if t_lm else 0
                prog['u_has_normal'].value = 1 if t_nrm else 0
                prog['u_has_spec'].value = 1 if t_spc else 0
                prog['u_has_refl'].value = 1 if t_rfl else 0
                prog['u_has_env'].value = 1 if t_env else 0
                prog['u_mat_class'].value = 10 if is_blush else MAT_CLASS_MAP.get(m['mat_type'], 6)
                prog['u_opacity'].value = blush_alpha if is_blush else 1.0
                if m['alpha_mode'] == 'opaque' and not is_blush:
                    ctx.depth_mask = True
                    prog['u_alpha_cutout'].value = 0.0
                elif m['alpha_mode'] == 'cutout_blend' and not is_blush:
                    ctx.depth_mask = True
                    prog['u_alpha_cutout'].value = 0.35
                else:
                    ctx.depth_mask = False
                    prog['u_alpha_cutout'].value = 0.01
                vao.render()
        ctx.depth_mask = True
        ctx.copy_framebuffer(resolve_fbo, msaa_fbo)
        raw = resolve_fbo.read(components=3)
        im = Image.frombytes('RGB', (W, H), raw).transpose(Image.FLIP_TOP_BOTTOM)
        im.save(out_path, quality=92)
        print("Saved", out_path)

    rots, trans = pose_dict_to_indexed(model, pose_dict)
    bm_ft, _ = compute_bone_matrices(model, rots, trans)
    draw_view((0.0, 1.35, 3.4), (0.0, 1.20, 0.0), 42.0, bm_ft, '.inspect/meiko_test_ftpose_v2.jpg', blush_alpha=0.25)

    bmap = model['bone_name_to_idx']
    rots_sing = {
        bmap['arm left shoulder 2']: (0, 0, -68),
        bmap['arm right shoulder 2']: (0, 0, 68),
        bmap['head neck upper']: (-5, 8, -4),
        bmap['head jaw']: (13.0, 0, 0),
    }
    trans_sing = {
        bmap['head mouth corner left']: (0.004, 0.005, -0.002),
        bmap['head mouth corner right']: (-0.004, 0.005, -0.002),
        bmap['head lip upper middle']: (0.0, 0.003, 0.0),
        bmap['head lip lower middle']: (0.0, -0.003, 0.0),
        bmap['head eyebrow left 2']: (0.0, 0.004, 0.0),
        bmap['head eyebrow right 2']: (0.0, 0.004, 0.0),
    }
    bm_s, _ = compute_bone_matrices(model, rots_sing, trans_sing)
    draw_view((0.18, 2.15, 0.72), (0.0, 2.12, 0.02), 34.0, bm_s, '.inspect/meiko_test_face_sing_v2.jpg', blush_alpha=0.32)


if __name__ == '__main__':
    render_test()
