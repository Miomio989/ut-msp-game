"""
OpenGL 4.5 Core (Headless EGL / Mesa llvmpipe) AAA PBR HDR Renderer for "Dark Serenity".
Features:
  - 2048x2048 directional sun PCF soft shadow mapping
  - Procedural volumetric sunset sky dome & moving layered 3D clouds
  - Full Cook-Torrance GGX PBR world shader (normal/roughness/emissive/8 dynamic lights/height mist)
  - Dedicated Meiko 214-bone GPU-skinned PBR+Anime-Cinematic shader (diffuse*AO, normal, spec, SSS skin, dual-tone rim)
  - Animated Fresnel-reflective dark water shader (river & fountain)
  - Additive VFX shaders: flickering candle flames, cathedral god-rays, arcane rune circles, 3D magic ribbons, rose petals & sparks
  - Multi-pass HDR Bloom + ACES Filmic Tone Mapping + Vignette + FXAA + "Dark Serenity" title overlay
"""
import math, os
import numpy as np
import moderngl
from PIL import Image

from estate_map import sunset_state, DOORS_Z, DOORS_Y, DOOR_HALF_W, CURTAIN_WIN_POS

TEX_DIR = "/tmp/work/textures"
MEIKO_DIR = "/tmp/work/meiko"

# ---- Math helpers ----
def mat4_perspective(fovy_deg, aspect, near, far):
    f = 1.0 / math.tan(math.radians(fovy_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m

def mat4_ortho(l, r, b, t, n, f):
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = 2.0 / (r - l); m[0, 3] = -(r + l) / (r - l)
    m[1, 1] = 2.0 / (t - b); m[1, 3] = -(t + b) / (t - b)
    m[2, 2] = -2.0 / (f - n); m[2, 3] = -(f + n) / (f - n)
    return m

def mat4_lookat(eye, target, up=(0.0, 1.0, 0.0)):
    eye = np.asarray(eye, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    up = np.asarray(up, dtype=np.float32)
    f = target - eye
    fl = np.linalg.norm(f)
    f = f / (fl if fl > 1e-6 else 1.0)
    if abs(float(np.dot(f, up))) > 0.995:
        up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    s = np.cross(f, up); s /= (np.linalg.norm(s) + 1e-8)
    u = np.cross(s, f)
    m = np.eye(4, dtype=np.float32)
    m[0, :3] = s; m[0, 3] = -np.dot(s, eye)
    m[1, :3] = u; m[1, 3] = -np.dot(u, eye)
    m[2, :3] = -f; m[2, 3] = np.dot(f, eye)
    return m

def mat4_trs(pos, rot_mat3=None, scale=(1.0, 1.0, 1.0)):
    m = np.eye(4, dtype=np.float32)
    if rot_mat3 is not None:
        m[:3, :3] = rot_mat3 * np.asarray(scale, dtype=np.float32)[None, :]
    else:
        m[0, 0], m[1, 1], m[2, 2] = scale
    m[:3, 3] = pos
    return m

def rot_y_mat3(rad):
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)

# ---- GLSL Shaders ----
SKY_VERT = """
#version 330
in vec2 in_pos;
out vec2 v_ndc;
void main() {
    v_ndc = in_pos;
    gl_Position = vec4(in_pos, 0.9999, 1.0);
}
"""

SKY_FRAG = """
#version 330
in vec2 v_ndc;
out vec4 fragColor;

uniform mat4 u_inv_vp;
uniform vec3 u_cam_pos;
uniform vec3 u_sun_dir;
uniform vec3 u_sun_col;
uniform vec3 u_sky_zenith;
uniform vec3 u_sky_horizon;
uniform vec3 u_cloud_lit;
uniform vec3 u_cloud_dark;
uniform float u_time;

float hash(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
}
float noise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = hash(i);
    float b = hash(i + vec2(1.0, 0.0));
    float c = hash(i + vec2(0.0, 1.0));
    float d = hash(i + vec2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}
float fbm(vec2 p) {
    float v = 0.0;
    float a = 0.5;
    mat2 rot = mat2(0.8, 0.6, -0.6, 0.8);
    for (int i = 0; i < 4; i++) {
        v += a * noise(p);
        p = rot * p * 2.05 + vec2(1.7, 9.2);
        a *= 0.5;
    }
    return v;
}

void main() {
    vec4 wp = u_inv_vp * vec4(v_ndc, 1.0, 1.0);
    vec3 rd = normalize(wp.xyz / wp.w - u_cam_pos);
    float y = max(rd.y, -0.05);

    // Rich vertical dusk/sunset atmospheric gradient
    float h_t = pow(clamp(1.0 - max(rd.y, 0.0), 0.0, 1.0), 2.4);
    vec3 sky = mix(u_sky_zenith, u_sky_horizon, h_t);

    // Intense solar scattering glow & sunset disc
    float sun_dot = max(dot(rd, normalize(u_sun_dir)), 0.0);
    float mie_wide = pow(sun_dot, 5.0) * 0.55;
    float mie_tight = pow(sun_dot, 36.0) * 1.15;
    float sun_disc = smoothstep(0.9968, 0.9988, sun_dot) * 5.2;
    sky += u_sun_col * (mie_wide * 0.65 + mie_tight + sun_disc);

    // Massive dark-fantasy volumetric layered cloud decks (two altitude layers!)
    if (rd.y > 0.015) {
        vec2 wind1 = vec2(u_time * 0.0085, -u_time * 0.0042);
        vec2 uv1 = rd.xz / (rd.y + 0.14) * 1.25 + wind1;
        float c1 = fbm(uv1);
        float c1_detail = fbm(uv1 * 2.4 - wind1 * 1.6);
        float cloud1 = smoothstep(0.36, 0.78, c1 * 0.75 + c1_detail * 0.35);

        // Directional self-shadowing toward sun for dramatic 3D storm-lit cloud undersides!
        vec2 sun_off = normalize(u_sun_dir.xz + vec2(0.001)) * 0.18;
        float c1_sun = fbm(uv1 + sun_off);
        float lit_edge = clamp((c1 - c1_sun) * 2.4 + 0.55, 0.0, 1.0);
        float silver_lining = pow(sun_dot, 4.0) * (1.0 - cloud1 * 0.55) * 1.35;

        vec3 col1 = mix(u_cloud_dark * 0.55, u_cloud_lit * 1.35, pow(clamp(lit_edge * 0.75 + pow(sun_dot, 2.2) * 0.55, 0.0, 1.0), 1.35));
        col1 += u_sun_col * silver_lining * 0.85;

        // Higher wispy sunset cirrus streak layer
        vec2 uv2 = rd.xz / (rd.y + 0.24) * 2.2 + wind1 * 1.8;
        float c2 = smoothstep(0.48, 0.85, fbm(uv2 * vec2(1.8, 0.7)));
        vec3 col2 = mix(u_cloud_lit * 0.8, u_sun_col * 1.1, pow(sun_dot, 2.0));

        float horizon_fade = smoothstep(0.015, 0.16, rd.y);
        sky = mix(sky, col2, c2 * 0.42 * horizon_fade);
        sky = mix(sky, col1, cloud1 * 0.88 * horizon_fade);
    } else {
        // Below horizon atmospheric mist band
        sky = mix(u_sky_horizon * 0.65, u_cloud_dark * 0.8, clamp(-rd.y * 8.0, 0.0, 1.0));
    }

    fragColor = vec4(sky, 1.0);
}
"""

SHADOW_STATIC_VERT = """
#version 330
in vec3 in_pos;
in vec2 in_uv;
uniform mat4 u_light_vp;
uniform mat4 u_model;
out vec2 v_uv;
void main() {
    v_uv = in_uv;
    gl_Position = u_light_vp * u_model * vec4(in_pos, 1.0);
}
"""

SHADOW_SKIN_VERT = """
#version 330
in vec3 in_pos;
in vec2 in_uv;
in ivec4 in_bidx;
in vec4 in_bwgt;
uniform mat4 u_light_vp;
uniform mat4 u_model;
uniform mat4 u_bones[214];
out vec2 v_uv;
void main() {
    v_uv = in_uv;
    mat4 skin = u_bones[in_bidx.x] * in_bwgt.x +
                u_bones[in_bidx.y] * in_bwgt.y +
                u_bones[in_bidx.z] * in_bwgt.z +
                u_bones[in_bidx.w] * in_bwgt.w;
    gl_Position = u_light_vp * u_model * skin * vec4(in_pos, 1.0);
}
"""

SHADOW_FRAG = """
#version 330
in vec2 v_uv;
uniform sampler2D u_diff;
uniform int u_alpha_cut;
void main() {
    if (u_alpha_cut == 1 && texture(u_diff, v_uv).a < 0.35) discard;
}
"""

WORLD_VERT = """
#version 330
in vec3 in_pos;
in vec3 in_nrm;
in vec3 in_tan;
in vec2 in_uv;

uniform mat4 u_vp;
uniform mat4 u_model;
uniform mat4 u_light_vp;

out vec3 v_wpos;
out vec3 v_wnrm;
out vec3 v_wtan;
out vec2 v_uv;
out vec4 v_lpos;

void main() {
    vec4 wp = u_model * vec4(in_pos, 1.0);
    v_wpos = wp.xyz;
    mat3 nm = mat3(u_model);
    v_wnrm = normalize(nm * in_nrm);
    v_wtan = normalize(nm * in_tan);
    v_uv = in_uv;
    v_lpos = u_light_vp * wp;
    gl_Position = u_vp * wp;
}
"""

WORLD_FRAG = """
#version 330
in vec3 v_wpos;
in vec3 v_wnrm;
in vec3 v_wtan;
in vec2 v_uv;
in vec4 v_lpos;

out vec4 fragColor;

uniform sampler2D u_diff;
uniform sampler2D u_norm;
uniform sampler2D u_rough;
uniform sampler2D u_emis;
uniform sampler2DShadow u_shadow;

uniform int u_use_tex;
uniform int u_use_norm;
uniform int u_use_rough;
uniform int u_use_emis;
uniform int u_alpha_cut;
uniform int u_is_water;
uniform float u_time;

uniform vec3 u_base_col;
uniform float u_rough_val;
uniform float u_metal_val;
uniform vec3 u_emis_col;
uniform float u_emis_mult;

uniform vec3 u_cam_pos;
uniform vec3 u_sun_dir;
uniform vec3 u_sun_col;
uniform vec3 u_hemi_sky;
uniform vec3 u_hemi_ground;
uniform vec3 u_fog_col;
uniform float u_fog_density;

uniform int u_n_lights;
uniform vec4 u_light_pos_rad[10]; // xyz=pos, w=radius
uniform vec4 u_light_col[10];     // rgb=color

const float PI = 3.14159265;

float shadow_pcf(vec4 lpos, float ndl) {
    vec3 p = lpos.xyz / lpos.w * 0.5 + 0.5;
    if (p.x < 0.01 || p.x > 0.99 || p.y < 0.01 || p.y > 0.99 || p.z > 0.995) return 1.0;
    float bias = max(0.0012 * (1.0 - ndl), 0.00045);
    vec2 ts = 1.0 / vec2(768.0);
    float s = texture(u_shadow, vec3(p.xy, p.z - bias)) * 0.4;
    s += texture(u_shadow, vec3(p.xy + vec2( 1.2,  0.6) * ts, p.z - bias)) * 0.15;
    s += texture(u_shadow, vec3(p.xy + vec2(-1.2, -0.6) * ts, p.z - bias)) * 0.15;
    s += texture(u_shadow, vec3(p.xy + vec2(-0.6,  1.2) * ts, p.z - bias)) * 0.15;
    s += texture(u_shadow, vec3(p.xy + vec2( 0.6, -1.2) * ts, p.z - bias)) * 0.15;
    return s;
}

vec3 brdf(vec3 N, vec3 V, vec3 L, vec3 albedo, float rough, float metal, vec3 radiance) {
    vec3 H = normalize(V + L);
    float ndl = max(dot(N, L), 0.0);
    if (ndl <= 0.0) return vec3(0.0);
    float ndv = max(dot(N, V), 0.001);
    float ndh = max(dot(N, H), 0.0);
    float hdv = max(dot(H, V), 0.0);

    vec3 F0 = mix(vec3(0.04), albedo, metal);
    float a = max(rough * rough, 0.04);
    float a2 = a * a;
    float denom = (ndh * ndh * (a2 - 1.0) + 1.0);
    float D = a2 / (PI * denom * denom + 1e-5);
    float k = (rough + 1.0) * (rough + 1.0) * 0.125;
    float G = (ndv / (ndv * (1.0 - k) + k)) * (ndl / (ndl * (1.0 - k) + k));
    vec3 F = F0 + (1.0 - F0) * pow(1.0 - hdv, 5.0);
    vec3 spec = (D * G * F) / (4.0 * ndv * ndl + 0.001);
    vec3 kd = (1.0 - F) * (1.0 - metal);
    return (kd * albedo / PI + spec) * radiance * ndl;
}

void main() {
    vec4 dtex = (u_use_tex == 1) ? texture(u_diff, v_uv) : vec4(1.0);
    if (u_alpha_cut == 1 && dtex.a < 0.35) discard;

    vec3 albedo = pow(dtex.rgb, vec3(2.15)) * u_base_col;
    float rough = (u_use_rough == 1) ? clamp(texture(u_rough, v_uv).r * u_rough_val, 0.08, 0.98) : u_rough_val;
    float metal = u_metal_val;

    vec3 N = normalize(v_wnrm);
    vec3 V_pre = normalize(u_cam_pos - v_wpos);
    // Only flip inward-facing thin double-sided cloth/hair/feathers; NEVER invert solid XPS CW meshes!
    if (u_alpha_cut == 1 && dot(N, V_pre) < 0.0) N = -N;
    vec3 T = normalize(v_wtan - N * dot(v_wtan, N));
    vec3 B = cross(N, T);
    if (u_use_norm == 1) {
        vec3 tn = texture(u_norm, v_uv).xyz * 2.0 - 1.0;
        N = normalize(mat3(T, B, N) * tn);
    }

    vec3 V = normalize(u_cam_pos - v_wpos);

    // Special animated reflective dark water shader!
    if (u_is_water == 1) {
        vec2 p = v_wpos.xz * 0.38;
        float w1 = sin(p.x * 2.1 + u_time * 1.6) * cos(p.y * 1.9 - u_time * 1.2);
        float w2 = sin((p.x - p.y) * 3.4 - u_time * 2.3) * 0.5;
        float w3 = cos((p.x + p.y) * 5.2 + u_time * 2.8) * 0.25;
        N = normalize(vec3((w1 + w2) * 0.075, 1.0, (w2 - w3) * 0.075));
        rough = 0.07;
        metal = 0.35;
        albedo = vec3(0.015, 0.032, 0.068);
    }

    vec3 Lsun = normalize(u_sun_dir);
    float ndl_sun = max(dot(N, Lsun), 0.0);
    float sh = shadow_pcf(v_lpos, ndl_sun);

    vec3 col = brdf(N, V, Lsun, albedo, rough, metal, u_sun_col) * (0.18 + 0.82 * sh);

    // Hemisphere GI ambient + subtle fake IBL sky reflection on glossy marble/gold/water
    vec3 hemi = mix(u_hemi_ground, u_hemi_sky, N.y * 0.5 + 0.5);
    col += albedo * hemi * (1.0 - metal * 0.55) * 0.72;

    vec3 R = reflect(-V, N);
    float fres = pow(1.0 - max(dot(N, V), 0.0), 4.0);
    vec3 env_col = mix(u_hemi_ground * 0.7, mix(u_hemi_sky * 1.3, u_sun_col * 0.9, pow(max(dot(R, Lsun), 0.0), 4.0)), clamp(R.y * 0.5 + 0.5, 0.0, 1.0));
    float water_boost = (u_is_water == 1) ? 1.65 : 1.0;
    col += env_col * mix(vec3(0.04), albedo, metal) * (1.0 - rough) * (0.45 + 0.95 * fres) * water_boost;
    if (u_is_water == 1) {
        col += mix(vec3(0.02, 0.04, 0.09), u_hemi_sky * 0.42, fres) + u_sun_col * pow(max(dot(R, Lsun), 0.0), 64.0) * 2.2;
    }

    // Dynamic local point lights (chandeliers, candelabras, street lanterns, magic wand!)
    for (int i = 0; i < u_n_lights; i++) {
        vec3 lp = u_light_pos_rad[i].xyz;
        float rad = u_light_pos_rad[i].w;
        vec3 toL = lp - v_wpos;
        float dist = length(toL);
        if (dist < rad) {
            float att = pow(clamp(1.0 - dist / rad, 0.0, 1.0), 2.0) / (1.0 + 0.05 * dist * dist);
            col += brdf(N, V, toL / max(dist, 0.001), albedo, rough, metal, u_light_col[i].rgb * att * 2.2);
        }
    }

    // Emissive stained glass, glowing palace windows, magic crystal
    if (u_use_emis == 1) {
        col += pow(texture(u_emis, v_uv).rgb, vec3(1.8)) * u_emis_mult;
    }
    col += u_emis_col;

    // Height-attenuated dark-fantasy atmospheric mist with Mie sun inscattering!
    float dist = length(u_cam_pos - v_wpos);
    float h_mist = exp(-max(v_wpos.y + 3.0, 0.0) * 0.065);
    float fog_amt = 1.0 - exp(-dist * u_fog_density * (0.45 + 0.95 * h_mist));
    fog_amt = clamp(fog_amt, 0.0, 0.90);
    float sun_scat = pow(max(dot(-V, Lsun), 0.0), 4.0);
    vec3 mist_col = mix(u_fog_col, u_sun_col * 0.65, sun_scat * 0.55);
    col = mix(col, mist_col, fog_amt);

    fragColor = vec4(col, u_is_water == 1 ? 0.94 : 1.0);
}
"""

MEIKO_VERT = """
#version 330
in vec3 in_pos;
in vec3 in_nrm;
in vec3 in_tan;
in vec2 in_uv;
in ivec4 in_bidx;
in vec4 in_bwgt;

uniform mat4 u_vp;
uniform mat4 u_model;
uniform mat4 u_light_vp;
uniform mat4 u_bones[214];

out vec3 v_wpos;
out vec3 v_wnrm;
out vec3 v_wtan;
out vec2 v_uv;
out vec4 v_lpos;

void main() {
    mat4 skin = u_bones[in_bidx.x] * in_bwgt.x +
                u_bones[in_bidx.y] * in_bwgt.y +
                u_bones[in_bidx.z] * in_bwgt.z +
                u_bones[in_bidx.w] * in_bwgt.w;
    vec4 sp = skin * vec4(in_pos, 1.0);
    vec4 wp = u_model * sp;
    v_wpos = wp.xyz;
    mat3 nm = mat3(u_model) * mat3(skin);
    v_wnrm = normalize(nm * in_nrm);
    v_wtan = normalize(nm * in_tan);
    v_uv = in_uv;
    v_lpos = u_light_vp * wp;
    gl_Position = u_vp * wp;
}
"""

MEIKO_FRAG = """
#version 330
in vec3 v_wpos;
in vec3 v_wnrm;
in vec3 v_wtan;
in vec2 v_uv;
in vec4 v_lpos;

out vec4 fragColor;

uniform sampler2D u_diff;
uniform sampler2D u_lm;
uniform sampler2D u_norm;
uniform sampler2D u_spec;
uniform sampler2DShadow u_shadow;

uniform int u_has_lm;
uniform int u_has_norm;
uniform int u_has_spec;
uniform int u_mat_type; // 0=cloth, 1=skin, 2=eye, 3=hair, 4=metal, 5=leather
uniform int u_alpha_mode; // 0=opaque, 1=blend

uniform vec3 u_cam_pos;
uniform vec3 u_sun_dir;
uniform vec3 u_sun_col;
uniform vec3 u_hemi_sky;
uniform vec3 u_hemi_ground;
uniform vec3 u_fog_col;
uniform float u_fog_density;
uniform int u_n_lights;
uniform vec4 u_light_pos_rad[10];
uniform vec4 u_light_col[10];

const float PI = 3.14159265;

float shadow_pcf(vec4 lpos, float ndl) {
    vec3 p = lpos.xyz / lpos.w * 0.5 + 0.5;
    if (p.x < 0.01 || p.x > 0.99 || p.y < 0.01 || p.y > 0.99 || p.z > 0.995) return 1.0;
    float bias = max(0.0014 * (1.0 - ndl), 0.0005);
    vec2 ts = 1.0 / vec2(768.0);
    float s = texture(u_shadow, vec3(p.xy, p.z - bias)) * 0.4;
    s += texture(u_shadow, vec3(p.xy + vec2( 1.2,  0.6) * ts, p.z - bias)) * 0.15;
    s += texture(u_shadow, vec3(p.xy + vec2(-1.2, -0.6) * ts, p.z - bias)) * 0.15;
    s += texture(u_shadow, vec3(p.xy + vec2(-0.6,  1.2) * ts, p.z - bias)) * 0.15;
    s += texture(u_shadow, vec3(p.xy + vec2( 0.6, -1.2) * ts, p.z - bias)) * 0.15;
    return s;
}

void main() {
    vec4 dtex = texture(u_diff, v_uv);
    if (u_alpha_mode == 0 && dtex.a < 0.35) discard;
    if (u_alpha_mode == 1 && dtex.a < 0.02) discard;

    vec3 albedo = pow(dtex.rgb, vec3(2.1));
    float ao = (u_has_lm == 1) ? mix(0.45, 1.0, texture(u_lm, v_uv).r) : 1.0;
    float spec_mask = (u_has_spec == 1) ? texture(u_spec, v_uv).r : 0.35;

    vec3 N = normalize(v_wnrm);
    vec3 V_pre = normalize(u_cam_pos - v_wpos);
    // Only flip inward-facing thin double-sided cloth/hair/feathers; NEVER invert solid XPS CW meshes!
    if ((u_mat_type == 0 || u_mat_type == 3) && dot(N, V_pre) < -0.15) N = -N;
    vec3 T = normalize(v_wtan - N * dot(v_wtan, N));
    vec3 B = cross(N, T);
    if (u_has_norm == 1) {
        vec3 tn = texture(u_norm, v_uv).xyz * 2.0 - 1.0;
        float nstr = (u_mat_type == 1) ? 0.35 : 0.85;
        N = normalize(mat3(T, B, N) * normalize(vec3(tn.xy * nstr, max(tn.z, 0.2))));
    }

    vec3 V = normalize(u_cam_pos - v_wpos);
    vec3 Lsun = normalize(u_sun_dir);
    float ndv = max(dot(N, V), 0.001);

    // Eyes: luminous, crisp anime-cinematic catchlight so Meiko always looks alive & expressive!
    if (u_mat_type == 2) {
        vec3 eye_col = albedo * (0.72 + 0.45 * u_sun_col) + vec3(0.06, 0.08, 0.12) * albedo;
        vec3 H = normalize(V + normalize(Lsun + vec3(0.0, 0.5, 0.3)));
        float catchlight = pow(max(dot(N, H), 0.0), 48.0) * 1.4;
        fragColor = vec4(eye_col + vec3(catchlight), dtex.a);
        return;
    }

    // Material parameters per outfit piece
    float rough = 0.48;
    float metal = 0.0;
    float spec_str = 0.45;
    if (u_mat_type == 1) { rough = 0.52; spec_str = 0.22; }      // skin
    else if (u_mat_type == 3) { rough = 0.32; spec_str = 0.65; } // hair
    else if (u_mat_type == 4) { rough = 0.18; metal = 0.88; spec_str = 1.25; } // silver crown/buckles
    else if (u_mat_type == 5) { rough = 0.24; metal = 0.18; spec_str = 0.95; } // glossy blue-crystal leather!

    float ndl_raw = dot(N, Lsun);
    float sh = shadow_pcf(v_lpos, max(ndl_raw, 0.0));
    // Soft wrap lighting + warm peach-rose SSS on skin (eliminates muddy gray anime shadows!)
    float wrap = (u_mat_type == 1) ? 0.42 : 0.16;
    float ndl = clamp((ndl_raw + wrap) / (1.0 + wrap), 0.0, 1.0);
    vec3 sss = (u_mat_type == 1) ? vec3(0.28, 0.10, 0.09) * smoothstep(-0.35, 0.45, ndl_raw) * (1.0 - ndl) : vec3(0.0);

    // Key sun lighting + soft idol beauty key fill from camera-up-side so face stays readable in dark halls!
    vec3 col = albedo * (u_sun_col * (ndl * (0.35 + 0.65 * sh)) + sss * u_sun_col);
    vec3 Hsun = normalize(V + Lsun);
    float shininess = mix(96.0, 10.0, rough);
    float sp_sun = pow(max(dot(N, Hsun), 0.0), shininess) * spec_str * (0.4 + 0.8 * spec_mask);
    col += mix(vec3(1.0), albedo, metal) * u_sun_col * sp_sun * (0.35 + 0.65 * sh);

    // Subtle beauty camera-fill key (keeps Meiko's face & eyes gorgeous inside dark gothic halls)
    vec3 Lcam = normalize(V + vec3(0.25, 0.45, 0.15));
    float ndl_cam = clamp((dot(N, Lcam) + 0.35) / 1.35, 0.0, 1.0);
    col += albedo * vec3(0.22, 0.19, 0.24) * ndl_cam * (u_mat_type == 1 ? 0.38 : 0.42);

    // Hemisphere ambient modulated by AO lightmap
    vec3 hemi = mix(u_hemi_ground, u_hemi_sky, N.y * 0.5 + 0.5);
    col += albedo * hemi * ao * (u_mat_type == 1 ? 0.62 : 0.76);

    // Dynamic local point lights (chandeliers, candles, lanterns, magic wand glow!)
    for (int i = 0; i < u_n_lights; i++) {
        vec3 lp = u_light_pos_rad[i].xyz;
        float rad = u_light_pos_rad[i].w;
        vec3 toL = lp - v_wpos;
        float dist = length(toL);
        if (dist < rad) {
            vec3 L = toL / max(dist, 0.001);
            float att = pow(clamp(1.0 - dist / rad, 0.0, 1.0), 1.8) / (1.0 + 0.04 * dist * dist);
            float nl = clamp((dot(N, L) + wrap) / (1.0 + wrap), 0.0, 1.0);
            vec3 H = normalize(V + L);
            float sp = pow(max(dot(N, H), 0.0), shininess) * spec_str * (0.4 + 0.8 * spec_mask);
            col += (albedo * nl + mix(vec3(1.0), albedo, metal) * sp) * u_light_col[i].rgb * att * (u_mat_type == 1 ? 1.15 : 1.85);
        }
    }

    // Iconic East-Asian / MBSE / meiko_preview.png Dual-Tone Fresnel Rim Light!
    float rim = pow(1.0 - ndv, 3.6);
    float sun_side = smoothstep(-0.15, 0.75, dot(N, Lsun));
    vec3 rim_col = mix(vec3(0.32, 0.56, 1.25), u_sun_col * 1.05, sun_side);
    col += rim_col * rim * (u_mat_type == 1 ? 0.28 : 0.55);

    // Gentle distance mist (less dense on hero so Meiko always pops cleanly!)
    float dist = length(u_cam_pos - v_wpos);
    float fog_amt = clamp((1.0 - exp(-dist * u_fog_density * 0.55)), 0.0, 0.45);
    col = mix(col, u_fog_col, fog_amt);

    fragColor = vec4(col, dtex.a);
}
"""

VFX_VERT = """
#version 330
in vec3 in_pos;
in vec2 in_uv;
in vec4 in_col;
uniform mat4 u_vp;
out vec2 v_uv;
out vec4 v_col;
void main() {
    v_uv = in_uv;
    v_col = in_col;
    gl_Position = u_vp * vec4(in_pos, 1.0);
}
"""

VFX_FRAG = """
#version 330
in vec2 v_uv;
in vec4 v_col;
uniform sampler2D u_tex;
uniform int u_use_tex;
out vec4 fragColor;
void main() {
    vec4 t = (u_use_tex == 1) ? texture(u_tex, v_uv) : vec4(1.0);
    vec4 c = t * v_col;
    if (c.a < 0.005) discard;
    fragColor = c;
}
"""

QUAD_VERT = """
#version 330
in vec2 in_pos;
out vec2 v_uv;
void main() {
    v_uv = in_pos * 0.5 + 0.5;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

BLOOM_EXTRACT_FRAG = """
#version 330
in vec2 v_uv;
uniform sampler2D u_hdr;
out vec4 fragColor;
void main() {
    vec3 c = texture(u_hdr, v_uv).rgb;
    float br = max(max(c.r, c.g), c.b);
    float soft = smoothstep(1.22, 2.35, br);
    fragColor = vec4(c * soft, 1.0);
}
"""

BLUR_FRAG = """
#version 330
in vec2 v_uv;
uniform sampler2D u_tex;
uniform vec2 u_dir;
out vec4 fragColor;
void main() {
    float w[5] = float[](0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);
    vec3 sum = texture(u_tex, v_uv).rgb * w[0];
    for (int i = 1; i < 5; i++) {
        sum += texture(u_tex, v_uv + u_dir * float(i)).rgb * w[i];
        sum += texture(u_tex, v_uv - u_dir * float(i)).rgb * w[i];
    }
    fragColor = vec4(sum, 1.0);
}
"""

POST_FRAG = """
#version 330
in vec2 v_uv;
uniform sampler2D u_hdr;
uniform sampler2D u_bloom1;
uniform sampler2D u_bloom2;
uniform sampler2D u_title;
uniform float u_title_alpha;
uniform float u_fade;
uniform float u_exposure;
out vec4 fragColor;

vec3 aces(vec3 x) {
    float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

void main() {
    vec2 ts = 1.0 / vec2(1280.0, 720.0);
    // Subtle luma-guided FXAA softening on sharp diagonal edges
    vec3 cC = texture(u_hdr, v_uv).rgb;
    vec3 cN = texture(u_hdr, v_uv + vec2(0.0, ts.y)).rgb;
    vec3 cS = texture(u_hdr, v_uv - vec2(0.0, ts.y)).rgb;
    vec3 cE = texture(u_hdr, v_uv + vec2(ts.x, 0.0)).rgb;
    vec3 cW = texture(u_hdr, v_uv - vec2(ts.x, 0.0)).rgb;
    float lC = dot(cC, vec3(0.299, 0.587, 0.114));
    float lMin = min(lC, min(min(dot(cN,vec3(0.3,0.6,0.1)), dot(cS,vec3(0.3,0.6,0.1))),
                             min(dot(cE,vec3(0.3,0.6,0.1)), dot(cW,vec3(0.3,0.6,0.1)))));
    float lMax = max(lC, max(max(dot(cN,vec3(0.3,0.6,0.1)), dot(cS,vec3(0.3,0.6,0.1))),
                             max(dot(cE,vec3(0.3,0.6,0.1)), dot(cW,vec3(0.3,0.6,0.1)))));
    vec3 hdr = ((lMax - lMin) > 0.18) ? mix(cC, 0.25 * (cN + cS + cE + cW), 0.35) : cC;

    vec3 bloom = texture(u_bloom1, v_uv).rgb * 0.42 + texture(u_bloom2, v_uv).rgb * 0.58;
    vec3 col = (hdr + bloom * 0.72) * u_exposure;

    // ACES Filmic Tone Mapping + Dark-Fantasy Split-Tone Color Grade
    col = aces(col);
    // Subtle dark-indigo shadow grade + warm crimson-gold highlight lift
    float lum = dot(col, vec3(0.299, 0.587, 0.114));
    col += vec3(-0.015, -0.008, 0.025) * (1.0 - lum) * 0.75;
    col *= mix(vec3(0.98, 0.96, 1.02), vec3(1.05, 0.98, 0.94), smoothstep(0.3, 0.85, lum));
    col = pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2));

    // Cinematic vignette
    vec2 vc = v_uv * 2.0 - 1.0;
    float vig = 1.0 - dot(vc * vec2(0.58, 0.72), vc * vec2(0.58, 0.72)) * 0.42;
    col *= clamp(vig, 0.55, 1.0);

    // "Dark Serenity" Title Card overlay (centered in upper-middle band)
    if (u_title_alpha > 0.001) {
        // Title texture is 1280x320 mapped into vertical band y=[0.30..0.74]
        if (v_uv.y > 0.28 && v_uv.y < 0.72) {
            float tv = 1.0 - (v_uv.y - 0.28) / 0.44;
            vec4 tt = texture(u_title, vec2(v_uv.x, tv));
            col = mix(col, tt.rgb, tt.a * u_title_alpha);
        }
    }

    col *= u_fade;
    fragColor = vec4(col, 1.0);
}
"""

class DarkSerenityRenderer:
    def __init__(self, world_data, meiko_data, width=1280, height=720):
        self.W = width
        self.H = height
        self.ctx = moderngl.create_standalone_context(backend="egl")
        self.ctx.enable(moderngl.DEPTH_TEST)

        self.world_data = world_data
        self.meiko_data = meiko_data
        self.tex_cache = {}

        # Compile shader programs
        self.prog_sky = self.ctx.program(vertex_shader=SKY_VERT, fragment_shader=SKY_FRAG)
        self.prog_sh_static = self.ctx.program(vertex_shader=SHADOW_STATIC_VERT, fragment_shader=SHADOW_FRAG)
        self.prog_sh_skin = self.ctx.program(vertex_shader=SHADOW_SKIN_VERT, fragment_shader=SHADOW_FRAG)
        self.prog_world = self.ctx.program(vertex_shader=WORLD_VERT, fragment_shader=WORLD_FRAG)
        self.prog_meiko = self.ctx.program(vertex_shader=MEIKO_VERT, fragment_shader=MEIKO_FRAG)
        self.prog_vfx = self.ctx.program(vertex_shader=VFX_VERT, fragment_shader=VFX_FRAG)
        self.prog_bext = self.ctx.program(vertex_shader=QUAD_VERT, fragment_shader=BLOOM_EXTRACT_FRAG)
        self.prog_blur = self.ctx.program(vertex_shader=QUAD_VERT, fragment_shader=BLUR_FRAG)
        self.prog_post = self.ctx.program(vertex_shader=QUAD_VERT, fragment_shader=POST_FRAG)

        # Framebuffers: Shadow (2048), Main HDR (W x H), Bloom1 (W/4 x H/4), Bloom2 (W/8 x H/8), Final (W x H)
        self.sh_depth = self.ctx.depth_texture((768, 768))
        self.sh_depth.compare_func = "<="
        self.sh_depth.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.sh_depth.repeat_x = False; self.sh_depth.repeat_y = False
        self.fbo_shadow = self.ctx.framebuffer(depth_attachment=self.sh_depth)

        self.hdr_tex = self.ctx.texture((self.W, self.H), 4, dtype="f2")
        self.hdr_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.hdr_depth = self.ctx.depth_renderbuffer((self.W, self.H))
        self.fbo_hdr = self.ctx.framebuffer([self.hdr_tex], self.hdr_depth)

        bw1, bh1 = self.W // 4, self.H // 4
        bw2, bh2 = self.W // 8, self.H // 8
        self.b1a = self.ctx.texture((bw1, bh1), 4, dtype="f2"); self.b1a.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.b1b = self.ctx.texture((bw1, bh1), 4, dtype="f2"); self.b1b.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.b2a = self.ctx.texture((bw2, bh2), 4, dtype="f2"); self.b2a.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.b2b = self.ctx.texture((bw2, bh2), 4, dtype="f2"); self.b2b.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.fbo_b1a = self.ctx.framebuffer([self.b1a]); self.fbo_b1b = self.ctx.framebuffer([self.b1b])
        self.fbo_b2a = self.ctx.framebuffer([self.b2a]); self.fbo_b2b = self.ctx.framebuffer([self.b2b])

        self.out_tex = self.ctx.texture((self.W, self.H), 3, dtype="f1")
        self.fbo_out = self.ctx.framebuffer([self.out_tex])

        # Fullscreen quad VAOs
        qbuf = self.ctx.buffer(np.array([-1,-1, 1,-1, -1,1, 1,1], dtype="f4"))
        self.vao_sky = self.ctx.simple_vertex_array(self.prog_sky, qbuf, "in_pos")
        self.vao_bext = self.ctx.simple_vertex_array(self.prog_bext, qbuf, "in_pos")
        self.vao_blur = self.ctx.simple_vertex_array(self.prog_blur, qbuf, "in_pos")
        self.vao_post = self.ctx.simple_vertex_array(self.prog_post, qbuf, "in_pos")

        # Dummy white/flat-normal textures
        self.tex_white = self.ctx.texture((2, 2), 4, bytes([255] * 16))
        self.tex_flat_norm = self.ctx.texture((2, 2), 4, bytes([128, 128, 255, 255] * 4))

        # Load VFX & Title textures
        self.tex_flame = self._load_tex(os.path.join(TEX_DIR, "particle_flame_rgba.png"), repeat=False)
        self.tex_spark = self._load_tex(os.path.join(TEX_DIR, "particle_spark_rgba.png"), repeat=False)
        self.tex_petal = self._load_tex(os.path.join(TEX_DIR, "particle_petal_rgba.png"), repeat=False)
        self.tex_mist = self._load_tex(os.path.join(TEX_DIR, "particle_mist_rgba.png"), repeat=False)
        self.tex_rune = self._load_tex(os.path.join(TEX_DIR, "rune_circle_rgba.png"), repeat=False)
        self.tex_title = self._load_tex(os.path.join(TEX_DIR, "title_card_rgba.png"), repeat=False)

        # Dynamic VFX streaming vertex buffer (up to 40,000 verts/frame)
        self.vfx_vbo = self.ctx.buffer(reserve=40000 * 9 * 4)
        self.vfx_vao = self.ctx.vertex_array(self.prog_vfx, [(self.vfx_vbo, "3f 2f 4f", "in_pos", "in_uv", "in_col")])

        # Build World & Prop Material Table + Upload GPU VAOs
        self._init_world_materials()
        self.static_vaos = self._upload_bucket_dict(world_data["static_meshes"])
        self.prop_vaos = {k: self._upload_bucket_dict(v) for k, v in world_data["dynamic_props"].items()}
        self.meiko_parts = self._upload_meiko(meiko_data)

    def _load_tex(self, path, repeat=True, mipmap=True):
        if path in self.tex_cache:
            return self.tex_cache[path]
        if not path or not os.path.exists(path):
            return self.tex_white
        img = Image.open(path).convert("RGBA")
        tex = self.ctx.texture(img.size, 4, img.tobytes())
        if mipmap:
            tex.build_mipmaps()
            tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
            tex.anisotropy = 8.0
        else:
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        tex.repeat_x = repeat; tex.repeat_y = repeat
        self.tex_cache[path] = tex
        return tex

    def _init_world_materials(self):
        td = lambda name: os.path.join(TEX_DIR, name)
        self.mats = {
            "gothic_stone": dict(diff=td("gothic_stone_wall_diff.png"), norm=td("gothic_stone_wall_norm.png"),
                                 rough=td("gothic_stone_wall_rough.png"), col=(0.92,0.92,0.98), r=0.88, m=0.05),
            "palace_facade": dict(diff=td("palace_facade_diff.png"), norm=td("palace_facade_norm.png"),
                                  rough=td("palace_facade_rough.png"), emis=td("palace_facade_emis.png"),
                                  col=(0.95,0.95,1.0), r=0.85, m=0.08, emult=1.85),
            "stained_glass_rose": dict(diff=td("stained_glass_rose_diff.png"), emis=td("stained_glass_rose_emis.png"),
                                       col=(1.0,1.0,1.0), r=0.18, m=0.05, emult=2.6),
            "courtyard_marble": dict(diff=td("courtyard_marble_diff.png"), norm=td("courtyard_marble_norm.png"),
                                     rough=td("courtyard_marble_rough.png"), col=(1.0,1.0,1.0), r=0.72, m=0.12),
            "bridge_cobble": dict(diff=td("bridge_cobble_diff.png"), norm=td("bridge_cobble_norm.png"),
                                  rough=td("bridge_cobble_rough.png"), col=(0.95,0.95,1.0), r=0.78, m=0.05),
            "velvet_carpet": dict(diff=td("velvet_carpet_diff.png"), norm=td("velvet_carpet_norm.png"),
                                  rough=td("velvet_carpet_rough.png"), col=(1.05,0.95,0.95), r=0.88, m=0.05),
            "velvet_curtain": dict(diff=td("velvet_curtain_diff.png"), norm=td("velvet_curtain_norm.png"),
                                   rough=td("velvet_curtain_rough.png"), col=(1.1,0.95,1.0), r=0.85, m=0.04),
            "carved_wood_door": dict(diff=td("carved_wood_door_diff.png"), norm=td("carved_wood_door_norm.png"),
                                     rough=td("carved_wood_door_rough.png"), col=(1.05,1.0,0.98), r=0.72, m=0.14),
            "gold_filigree": dict(diff=td("gold_filigree_diff.png"), norm=td("gold_filigree_norm.png"),
                                  rough=td("gold_filigree_rough.png"), col=(1.15,1.02,0.84), r=0.45, m=0.82),
            "oak_bark": dict(diff=td("oak_bark_diff.png"), norm=td("oak_bark_norm.png"),
                             col=(0.95,0.90,0.88), r=0.92, m=0.0),
            "oak_foliage": dict(diff=td("oak_foliage_rgba.png"), col=(1.0,0.96,0.96), r=0.82, m=0.0, cut=1),
            "rose_bush": dict(diff=td("rose_bush_rgba.png"), col=(1.05,0.96,0.96), r=0.72, m=0.0, cut=1),
            "paper_fan": dict(diff=td("paper_fan_rgba.png"), col=(1.25,1.15,1.08), r=0.45, m=0.18, cut=1, ecol=(0.14, 0.05, 0.04)),
            "dark_iron": dict(col=(0.08,0.08,0.11), r=0.36, m=0.78),
            "dark_roof": dict(diff=td("gothic_stone_wall_diff.png"), norm=td("gothic_stone_wall_norm.png"),
                              col=(0.32,0.34,0.48), r=0.48, m=0.22),
            "lantern_glow": dict(col=(1.0,0.75,0.35), r=0.2, m=0.0, ecol=(2.8, 1.55, 0.55)),
            "candle_wax": dict(col=(0.92,0.86,0.74), r=0.62, m=0.0, ecol=(0.12, 0.06, 0.02)),
            "crystal_glass": dict(col=(0.78,0.85,0.96), r=0.08, m=0.18, ecol=(0.14, 0.14, 0.18)),
            "wine_bottle": dict(col=(0.04,0.09,0.05), r=0.10, m=0.12),
            "crimson_wine": dict(col=(0.58,0.03,0.09), r=0.07, m=0.10, ecol=(0.24, 0.02, 0.04)),
            "crimson_rose": dict(col=(0.68,0.04,0.11), r=0.45, m=0.0, ecol=(0.10, 0.01, 0.02)),
            "rose_stem": dict(col=(0.06,0.22,0.09), r=0.65, m=0.0),
            "rose_leaf": dict(col=(0.05,0.20,0.08), r=0.55, m=0.0),
            "magic_crystal": dict(col=(1.0,0.45,0.65), r=0.08, m=0.1, ecol=(3.2, 1.15, 1.95)),
            "water": dict(col=(0.04,0.07,0.12), r=0.08, m=0.15, water=1),
            "distant_mountain": dict(diff=td("gothic_stone_wall_diff.png"), col=(0.24,0.22,0.32), r=0.95, m=0.0),
        }
        # Pre-load all material GPU textures
        for m in self.mats.values():
            m["t_diff"] = self._load_tex(m["diff"]) if "diff" in m else self.tex_white
            m["t_norm"] = self._load_tex(m["norm"]) if "norm" in m else self.tex_flat_norm
            m["t_rough"] = self._load_tex(m["rough"]) if "rough" in m else self.tex_white
            m["t_emis"] = self._load_tex(m["emis"]) if "emis" in m else self.tex_white

    def _upload_bucket_dict(self, bdict):
        res = []
        for mat_name, d in bdict.items():
            nv = len(d["pos"])
            inter = np.zeros((nv, 11), dtype=np.float32)
            inter[:, 0:3] = d["pos"]
            inter[:, 3:6] = d["nrm"]
            inter[:, 6:9] = d["tan"]
            inter[:, 9:11] = d["uv"]
            vbo = self.ctx.buffer(inter.tobytes())
            ibo = self.ctx.buffer(d["tris"].astype(np.uint32).tobytes())
            vao = self.ctx.vertex_array(self.prog_world, [(vbo, "3f 3f 3f 2f", "in_pos", "in_nrm", "in_tan", "in_uv")], ibo)
            vao_sh = self.ctx.vertex_array(self.prog_sh_static, [(vbo, "3f 24x 2f", "in_pos", "in_uv")], ibo)
            res.append({"mat": mat_name, "vao": vao, "vao_sh": vao_sh})
        return res

    def _upload_meiko(self, mdata):
        type_map = {"cloth": 0, "skin": 1, "eye": 2, "hair": 3, "metal": 4, "leather": 5}
        parts = []
        # Sort so opaque parts draw first, alpha-blend parts (eyebrows/lashes/eyedetail/feathers2) draw last!
        sorted_parts = sorted(mdata["parts"], key=lambda p: (1 if p["alpha_blend"] else 0))
        for p in sorted_parts:
            nv = len(p["pos"])
            f_arr = np.zeros((nv, 15), dtype=np.float32)
            f_arr[:, 0:3] = p["pos"]
            f_arr[:, 3:6] = p["nrm"]
            f_arr[:, 6:9] = p["tan"]
            f_arr[:, 9:11] = p["uv"]
            f_arr[:, 11:15] = p["bwgt"]
            vbo_f = self.ctx.buffer(f_arr.tobytes())
            vbo_i = self.ctx.buffer(p["bidx"].astype(np.int32).tobytes())
            ibo = self.ctx.buffer(p["tris"].astype(np.uint32).tobytes())
            vao = self.ctx.vertex_array(
                self.prog_meiko,
                [(vbo_f, "3f 3f 3f 2f 4f", "in_pos", "in_nrm", "in_tan", "in_uv", "in_bwgt"),
                 (vbo_i, "4i", "in_bidx")],
                ibo
            )
            vao_sh = self.ctx.vertex_array(
                self.prog_sh_skin,
                [(vbo_f, "3f 24x 2f 4f", "in_pos", "in_uv", "in_bwgt"),
                 (vbo_i, "4i", "in_bidx")],
                ibo
            )
            mp = lambda fn: os.path.join(MEIKO_DIR, fn) if fn else None
            parts.append({
                "name": p["name"],
                "vao": vao,
                "vao_sh": vao_sh,
                "t_diff": self._load_tex(mp(p["diff_tex"]), repeat=True),
                "t_lm": self._load_tex(mp(p["lm_tex"]), repeat=True) if p["lm_tex"] else self.tex_white,
                "t_norm": self._load_tex(mp(p["nrm_tex"]), repeat=True) if p["nrm_tex"] else self.tex_flat_norm,
                "t_spec": self._load_tex(mp(p["spec_tex"]), repeat=True) if p["spec_tex"] else self.tex_white,
                "has_lm": 1 if p["lm_tex"] else 0,
                "has_norm": 1 if p["nrm_tex"] else 0,
                "has_spec": 1 if p["spec_tex"] else 0,
                "mat_type": type_map.get(p["mat_type"], 0),
                "alpha_blend": p["alpha_blend"],
            })
        return parts

    def _draw_world_buckets(self, buckets, model_mat, shadow_pass=False):
        m_bytes = model_mat.T.astype(np.float32).tobytes()
        if shadow_pass:
            self.prog_sh_static["u_model"].write(m_bytes)
            for item in buckets:
                m = self.mats.get(item["mat"], self.mats["gothic_stone"])
                if m.get("water", 0) or item["mat"] == "distant_mountain":
                    continue
                cut = m.get("cut", 0)
                self.prog_sh_static["u_alpha_cut"].value = cut
                if cut:
                    m["t_diff"].use(0)
                    self.prog_sh_static["u_diff"].value = 0
                item["vao_sh"].render()
        else:
            self.prog_world["u_model"].write(m_bytes)
            for item in buckets:
                m = self.mats.get(item["mat"], self.mats["gothic_stone"])
                m["t_diff"].use(0); m["t_norm"].use(1); m["t_rough"].use(2); m["t_emis"].use(3)
                self.prog_world["u_use_tex"].value = 1 if "diff" in m else 0
                self.prog_world["u_use_norm"].value = 1 if "norm" in m else 0
                self.prog_world["u_use_rough"].value = 1 if "rough" in m else 0
                self.prog_world["u_use_emis"].value = 1 if "emis" in m else 0
                self.prog_world["u_alpha_cut"].value = m.get("cut", 0)
                self.prog_world["u_is_water"].value = m.get("water", 0)
                self.prog_world["u_base_col"].value = m.get("col", (1.0, 1.0, 1.0))
                self.prog_world["u_rough_val"].value = m.get("r", 0.65)
                self.prog_world["u_metal_val"].value = m.get("m", 0.0)
                self.prog_world["u_emis_col"].value = m.get("ecol", (0.0, 0.0, 0.0))
                self.prog_world["u_emis_mult"].value = m.get("emult", 1.0)
                item["vao"].render()

    def _build_billboards(self, items, cam_right, cam_up):
        """Convert list of (pos3, size_w, size_h, col4, rot) into triangle vertex array (N*6, 9)."""
        if not items:
            return None
        out = np.zeros((len(items) * 6, 9), dtype=np.float32)
        cr = np.asarray(cam_right, dtype=np.float32)
        cu = np.asarray(cam_up, dtype=np.float32)
        for i, (pos, sw, sh, col, rot) in enumerate(items):
            p = np.asarray(pos, dtype=np.float32)
            if rot != 0.0:
                ca, sa = math.cos(rot), math.sin(rot)
                rx = cr * ca + cu * sa
                ry = -cr * sa + cu * ca
            else:
                rx, ry = cr, cu
            r = rx * (sw * 0.5); u = ry * (sh * 0.5)
            v0 = p - r - u; v1 = p + r - u; v2 = p + r + u; v3 = p - r + u
            k = i * 6
            out[k + 0, :3] = v0; out[k + 0, 3:5] = (0, 1); out[k + 0, 5:9] = col
            out[k + 1, :3] = v1; out[k + 1, 3:5] = (1, 1); out[k + 1, 5:9] = col
            out[k + 2, :3] = v2; out[k + 2, 3:5] = (1, 0); out[k + 2, 5:9] = col
            out[k + 3, :3] = v0; out[k + 3, 3:5] = (0, 1); out[k + 3, 5:9] = col
            out[k + 4, :3] = v2; out[k + 4, 3:5] = (1, 0); out[k + 4, 5:9] = col
            out[k + 5, :3] = v3; out[k + 5, 3:5] = (0, 0); out[k + 5, 5:9] = col
        return out

    def _draw_vfx_array(self, verts_arr, tex, additive=True):
        if verts_arr is None or len(verts_arr) == 0:
            return
        self.ctx.enable(moderngl.BLEND)
        if additive:
            self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE)
        else:
            self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
        self.ctx.depth_mask = False
        if tex is not None:
            tex.use(0)
            self.prog_vfx["u_tex"].value = 0
            self.prog_vfx["u_use_tex"].value = 1
        else:
            self.prog_vfx["u_use_tex"].value = 0
        n = min(len(verts_arr), 39990)
        self.vfx_vbo.write(verts_arr[:n].astype(np.float32).tobytes())
        self.vfx_vao.render(moderngl.TRIANGLES, vertices=n)
        self.ctx.depth_mask = True
        self.ctx.disable(moderngl.BLEND)

    def render_frame(self, state):
        """
        Render one complete 1280x720 RGB frame from frame state dictionary:
          t, cam_pos, cam_target, fov, meiko_model (4x4), bone_mats (214,4,4),
          door_open (0..1), curtain_open (0..1), prop_xforms (dict prop_name -> 4x4),
          extra_lights (list of (x,y,z,r,g,b,rad)), vfx_runes, vfx_ribbons, vfx_sparks, vfx_petals,
          title_alpha, fade, exposure
        Returns (H, W, 3) uint8 numpy RGB array (top-down ready for PIL/ffmpeg).
        """
        t = float(state["t"])
        ss = sunset_state(t)
        cam_pos = np.asarray(state["cam_pos"], dtype=np.float32)
        cam_target = np.asarray(state["cam_target"], dtype=np.float32)
        fov = float(state.get("fov", 44.0))

        V = mat4_lookat(cam_pos, cam_target)
        P = mat4_perspective(fov, self.W / self.H, 0.15, 520.0)
        VP = P @ V
        inv_VP = np.linalg.inv(VP)
        cam_right = V[0, :3]
        cam_up = V[1, :3]

        # Shadow frustum centered smoothly on Meiko (or cam_target) for crisp grounded shadows!
        focus = np.asarray(state.get("focus_pos", cam_target), dtype=np.float32)
        sun_dir = ss["sun_dir"]
        l_eye = focus + sun_dir * 45.0
        l_V = mat4_lookat(l_eye, focus)
        l_P = mat4_ortho(-24.0, 24.0, -24.0, 24.0, 4.0, 115.0)
        light_VP = l_P @ l_V

        # Pack Meiko 214 bone skinning matrices (column-major transpose for OpenGL uniform!)
        bones = state["bone_mats"]  # (214, 4, 4)
        bones_gl = np.ascontiguousarray(bones.transpose(0, 2, 1), dtype=np.float32)
        meiko_model = state["meiko_model"]

        # Articulated dynamic architectural prop transforms:
        # 1. Grand Double Doors (hinged cleanly at x = -2.35 and +2.35, z = DOORS_Z, y = DOORS_Y)
        door_ang = float(state.get("door_open", 0.0)) * math.radians(78.0)
        # Swing INWARD (-Z into foyer) as Meiko pushes them open!
        m_door_l = mat4_trs((-DOOR_HALF_W, DOORS_Y, DOORS_Z), rot_y_mat3(+door_ang))
        m_door_r = mat4_trs((+DOOR_HALF_W, DOORS_Y, DOORS_Z), rot_y_mat3(-door_ang))

        # 2. Articulated Velvet Curtains at East Mezzanine Cathedral Window (x = 21.7, y = 7.6, z = -25.7..-19.3)
        c_open = float(state.get("curtain_open", 0.0))
        c_scale_z = 1.0 - 0.68 * c_open  # gathers smoothly toward window edges as Meiko sweeps them apart!
        sway = 0.04 * math.sin(t * 2.1)
        m_curt_n = mat4_trs((21.7 + sway, 7.65, -25.75), None, (1.0, 1.0, c_scale_z))
        # South panel mirrored from z=-19.25 inward (-Z)
        m_curt_s = mat4_trs((21.7 - sway, 7.65, -19.25), None, (1.0, 1.0, -c_scale_z))

        dyn_draws = [
            ("door_left", m_door_l),
            ("door_right", m_door_r),
            ("velvet_curtain", m_curt_n),
            ("velvet_curtain", m_curt_s),
        ]
        for pname, pmat in state.get("prop_xforms", {}).items():
            if pname in self.prop_vaos:
                dyn_draws.append((pname, pmat))

        # ==================== PASS 1: 2048x2048 SHADOW MAP ====================
        self.fbo_shadow.use()
        self.ctx.viewport = (0, 0, 768, 768)
        self.ctx.clear(depth=1.0)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.BLEND)
        l_vp_bytes = light_VP.T.astype(np.float32).tobytes()
        self.prog_sh_static["u_light_vp"].write(l_vp_bytes)
        self._draw_world_buckets(self.static_vaos, np.eye(4, dtype=np.float32), shadow_pass=True)
        for pname, pmat in dyn_draws:
            self._draw_world_buckets(self.prop_vaos[pname], pmat, shadow_pass=True)

        # Meiko shadow cast
        self.prog_sh_skin["u_light_vp"].write(l_vp_bytes)
        self.prog_sh_skin["u_model"].write(meiko_model.T.astype(np.float32).tobytes())
        self.prog_sh_skin["u_bones"].write(bones_gl.tobytes())
        for part in self.meiko_parts:
            if part["alpha_blend"]:
                continue
            self.prog_sh_skin["u_alpha_cut"].value = 0
            part["vao_sh"].render()

        # ==================== PASS 2: MAIN HDR 1280x720 SCENE ====================
        self.fbo_hdr.use()
        self.ctx.viewport = (0, 0, self.W, self.H)
        self.ctx.clear(0.02, 0.02, 0.04, 1.0, depth=1.0)

        # (Sky deferred until after opaque geometry for early-Z depth culling!)

        # Select 10 nearest/most important active dynamic lights around focus!
        all_lights = list(state.get("extra_lights", []))
        w_lights = sorted(
            self.world_data["point_lights"],
            key=lambda l: (l[0] - focus[0])**2 + (l[1] - focus[1])**2 + (l[2] - focus[2])**2
        )
        for wl in w_lights:
            if len(all_lights) >= 10:
                break
            # Subtle organic candle/lantern flicker
            flick = 0.90 + 0.14 * math.sin(t * 7.3 + wl[0] * 1.7 + wl[2] * 0.9)
            all_lights.append((wl[0], wl[1], wl[2], wl[3] * flick, wl[4] * flick, wl[5] * flick, wl[6]))
        n_lights = min(10, len(all_lights))
        l_pr = np.zeros((10, 4), dtype=np.float32)
        l_cl = np.zeros((10, 4), dtype=np.float32)
        for i in range(n_lights):
            lx, ly, lz, lr, lg, lb, lrad = all_lights[i]
            l_pr[i] = (lx, ly, lz, lrad)
            l_cl[i] = (lr, lg, lb, 1.0)

        fog_dens = float(state.get("fog_density", 0.0085))
        vp_bytes = VP.T.astype(np.float32).tobytes()

        # 2B. World & Dynamic Props PBR Pass
        self.sh_depth.use(4)
        pw = self.prog_world
        pw["u_vp"].write(vp_bytes)
        pw["u_light_vp"].write(l_vp_bytes)
        pw["u_diff"].value = 0; pw["u_norm"].value = 1; pw["u_rough"].value = 2; pw["u_emis"].value = 3; pw["u_shadow"].value = 4
        pw["u_time"].value = t
        pw["u_cam_pos"].value = tuple(cam_pos)
        pw["u_sun_dir"].value = tuple(sun_dir)
        pw["u_sun_col"].value = tuple(ss["sun_col"])
        pw["u_hemi_sky"].value = tuple(ss["hemi_sky"])
        pw["u_hemi_ground"].value = tuple(ss["hemi_ground"])
        pw["u_fog_col"].value = tuple(ss["fog_col"])
        pw["u_fog_density"].value = fog_dens
        pw["u_n_lights"].value = n_lights
        pw["u_light_pos_rad"].write(l_pr.tobytes())
        pw["u_light_col"].write(l_cl.tobytes())

        self._draw_world_buckets(self.static_vaos, np.eye(4, dtype=np.float32), shadow_pass=False)
        for pname, pmat in dyn_draws:
            self._draw_world_buckets(self.prop_vaos[pname], pmat, shadow_pass=False)

        # 2C. Meiko Hero 214-Bone Skinned Pass
        pm = self.prog_meiko
        pm["u_vp"].write(vp_bytes)
        pm["u_model"].write(meiko_model.T.astype(np.float32).tobytes())
        pm["u_light_vp"].write(l_vp_bytes)
        pm["u_bones"].write(bones_gl.tobytes())
        pm["u_diff"].value = 0; pm["u_lm"].value = 1; pm["u_norm"].value = 2; pm["u_spec"].value = 3; pm["u_shadow"].value = 4
        pm["u_cam_pos"].value = tuple(cam_pos)
        pm["u_sun_dir"].value = tuple(sun_dir)
        pm["u_sun_col"].value = tuple(ss["sun_col"])
        pm["u_hemi_sky"].value = tuple(ss["hemi_sky"])
        pm["u_hemi_ground"].value = tuple(ss["hemi_ground"])
        pm["u_fog_col"].value = tuple(ss["fog_col"])
        pm["u_fog_density"].value = fog_dens
        pm["u_n_lights"].value = n_lights
        pm["u_light_pos_rad"].write(l_pr.tobytes())
        pm["u_light_col"].write(l_cl.tobytes())

        self.ctx.enable(moderngl.CULL_FACE)
        self.ctx.front_face = "cw"
        self.ctx.cull_face = "back"
        for part in self.meiko_parts:
            part["t_diff"].use(0); part["t_lm"].use(1); part["t_norm"].use(2); part["t_spec"].use(3)
            pm["u_has_lm"].value = part["has_lm"]
            pm["u_has_norm"].value = part["has_norm"]
            pm["u_has_spec"].value = part["has_spec"]
            pm["u_mat_type"].value = part["mat_type"]
            if part["alpha_blend"]:
                self.ctx.enable(moderngl.BLEND)
                self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
                pm["u_alpha_mode"].value = 1
                part["vao"].render()
                self.ctx.disable(moderngl.BLEND)
            else:
                pm["u_alpha_mode"].value = 0
                part["vao"].render()
        self.ctx.disable(moderngl.CULL_FACE)
        self.ctx.front_face = "ccw"

                # 2C-sky. Depth-culled Volumetric Procedural Sunset Sky & Clouds (only shades visible sky pixels!)
        self.ctx.depth_mask = False
        self.ctx.depth_func = "<="
        self.prog_sky["u_inv_vp"].write(inv_VP.T.astype(np.float32).tobytes())
        self.prog_sky["u_cam_pos"].value = tuple(cam_pos)
        self.prog_sky["u_sun_dir"].value = tuple(sun_dir)
        self.prog_sky["u_sun_col"].value = tuple(ss["sun_col"])
        self.prog_sky["u_sky_zenith"].value = tuple(ss["sky_zenith"])
        self.prog_sky["u_sky_horizon"].value = tuple(ss["sky_horizon"])
        self.prog_sky["u_cloud_lit"].value = tuple(ss["cloud_lit"])
        self.prog_sky["u_cloud_dark"].value = tuple(ss["cloud_dark"])
        self.prog_sky["u_time"].value = t
        self.vao_sky.render(moderngl.TRIANGLE_STRIP)
        self.ctx.depth_func = "<"
        self.ctx.depth_mask = True

        # 2D. Additive & Alpha VFX Pass (Flames, Cathedral God-Rays, Magic Runes, 3D Ribbons, Sparks, Petals!)
        self.prog_vfx["u_vp"].write(vp_bytes)

        # Flickering candle & Gothic lantern flames
        fl_items = []
        for idx_f, (fx, fy, fz, fs) in enumerate(self.world_data["flames"]):
            flick = 0.86 + 0.22 * math.sin(t * 11.5 + idx_f * 2.13)
            sway_x = 0.02 * math.sin(t * 9.0 + idx_f)
            fl_items.append(((fx + sway_x, fy, fz), fs * 0.9 * flick, fs * 1.45 * flick, (2.2, 1.4, 0.75, 0.95), 0.0))
        self._draw_vfx_array(self._build_billboards(fl_items, cam_right, cam_up), self.tex_flame, additive=True)

        # Volumetric Golden Sunset God-Rays pouring through the East Mezzanine Cathedral Window as curtains open!
        if c_open > 0.05:
            ray_verts = []
            ray_alpha = 0.22 * c_open
            rc = (ss["sun_col"][0] * 1.2, ss["sun_col"][1] * 0.95, ss["sun_col"][2] * 0.7, ray_alpha)
            rc0 = (rc[0], rc[1], rc[2], 0.0)
            for rz_off in (-1.9, -0.5, 0.9, 2.1):
                z_w = -22.5 + rz_off
                # Angled volumetric light beam entering from East window (x=22.4, y=13.5) down onto Mezzanine floor (x=14.2, y=7.6)
                p0 = (22.2, 13.8, z_w - 0.55); p1 = (22.2, 13.8, z_w + 0.55)
                p2 = (14.0, 7.65, z_w + 1.15); p3 = (14.0, 7.65, z_w - 1.15)
                for tri in [(p0, p1, p2, rc, rc, rc0), (p0, p2, p3, rc, rc0, rc0)]:
                    for k in range(3):
                        ray_verts.append((*tri[k], 0.25 + 0.5 * (k == 1), 0.15 + 0.7 * (k == 2), *tri[k + 3]))
            self._draw_vfx_array(np.array(ray_verts, dtype=np.float32), self.tex_mist, additive=True)

        # Arcane Magic Rune Circles (list of (pos3, radius, rot_rad, tilt_x, col4))
        runes = state.get("vfx_runes", [])
        if runes:
            r_verts = []
            for rpos, rad, rot, tilt_x, col4 in runes:
                rp = np.asarray(rpos, dtype=np.float32)
                ca, sa = math.cos(rot), math.sin(rot)
                ct, st = math.cos(tilt_x), math.sin(tilt_x)
                # Quad corners in XZ plane rotated by rot then tilted by tilt_x
                cs = [(-rad, -rad, 0, 0), (rad, -rad, 1, 0), (rad, rad, 1, 1), (-rad, rad, 0, 1)]
                pts = []
                for lx, lz, u, v in cs:
                    x1 = lx * ca - lz * sa; z1 = lx * sa + lz * ca
                    y2 = -z1 * st; z2 = z1 * ct
                    pts.append((rp[0] + x1, rp[1] + y2, rp[2] + z2, u, v))
                for idx in (0, 1, 2, 0, 2, 3):
                    r_verts.append((*pts[idx], *col4))
            self._draw_vfx_array(np.array(r_verts, dtype=np.float32), self.tex_rune, additive=True)

        # 3D Magic Wand Trailing Energy Ribbons (list of (pts_list, width, col4))
        ribbons = state.get("vfx_ribbons", [])
        if ribbons:
            rb_verts = []
            for rpts, rw, col4 in ribbons:
                if len(rpts) < 2: continue
                n_rp = len(rpts)
                for i in range(n_rp - 1):
                    u0, u1 = i / (n_rp - 1), (i + 1) / (n_rp - 1)
                    p0 = np.asarray(rpts[i], dtype=np.float32)
                    p1 = np.asarray(rpts[i + 1], dtype=np.float32)
                    d = p1 - p0; d /= (np.linalg.norm(d) + 1e-6)
                    vdir = cam_pos - p0; vdir /= (np.linalg.norm(vdir) + 1e-6)
                    side = np.cross(d, vdir); sl = np.linalg.norm(side)
                    side = side / (sl if sl > 1e-4 else 1.0)
                    w0 = rw * math.sin(u0 * math.pi)
                    w1 = rw * math.sin(u1 * math.pi)
                    a0 = (col4[0], col4[1], col4[2], col4[3] * u0)
                    a1 = (col4[0], col4[1], col4[2], col4[3] * u1)
                    q0, q1 = p0 - side * w0, p0 + side * w0
                    q2, q3 = p1 + side * w1, p1 - side * w1
                    for pt, uv, cc in [(q0,(0,u0),a0),(q1,(1,u0),a0),(q2,(1,u1),a1),
                                       (q0,(0,u0),a0),(q2,(1,u1),a1),(q3,(0,u1),a1)]:
                        rb_verts.append((pt[0], pt[1], pt[2], uv[0], uv[1], cc[0], cc[1], cc[2], cc[3]))
            if rb_verts:
                self._draw_vfx_array(np.array(rb_verts, dtype=np.float32), self.tex_spark, additive=True)

        # Glowing Arcane Sparks & Floating Luminous Dust Motes
        sparks = state.get("vfx_sparks", [])
        if sparks:
            self._draw_vfx_array(self._build_billboards(sparks, cam_right, cam_up), self.tex_spark, additive=True)

        # Falling Crimson Rose Petals (alpha-blended)
        petals = state.get("vfx_petals", [])
        if petals:
            self._draw_vfx_array(self._build_billboards(petals, cam_right, cam_up), self.tex_petal, additive=False)

        # ==================== PASS 3: MULTI-PASS HDR BLOOM & FILMIC POST ====================
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.BLEND)
        bw1, bh1 = self.W // 4, self.H // 4
        bw2, bh2 = self.W // 8, self.H // 8

        # Extract bright highlights into B1A
        self.fbo_b1a.use(); self.ctx.viewport = (0, 0, bw1, bh1)
        self.hdr_tex.use(0); self.prog_bext["u_hdr"].value = 0
        self.vao_bext.render(moderngl.TRIANGLE_STRIP)

        # Separable Gaussian blur pass 1 (quarter-res)
        self.fbo_b1b.use()
        self.b1a.use(0); self.prog_blur["u_tex"].value = 0; self.prog_blur["u_dir"].value = (1.5 / bw1, 0.0)
        self.vao_blur.render(moderngl.TRIANGLE_STRIP)
        self.fbo_b1a.use()
        self.b1b.use(0); self.prog_blur["u_dir"].value = (0.0, 1.5 / bh1)
        self.vao_blur.render(moderngl.TRIANGLE_STRIP)

        # Downsample & wider blur pass 2 (eighth-res wide cinema halation!)
        self.fbo_b2a.use(); self.ctx.viewport = (0, 0, bw2, bh2)
        self.b1a.use(0); self.prog_blur["u_dir"].value = (2.2 / bw2, 0.0)
        self.vao_blur.render(moderngl.TRIANGLE_STRIP)
        self.fbo_b2b.use()
        self.b2a.use(0); self.prog_blur["u_dir"].value = (0.0, 2.2 / bh2)
        self.vao_blur.render(moderngl.TRIANGLE_STRIP)

        # Final ACES Filmic Composite + FXAA + Title Overlay
        self.fbo_out.use(); self.ctx.viewport = (0, 0, self.W, self.H)
        self.hdr_tex.use(0); self.b1a.use(1); self.b2b.use(2); self.tex_title.use(3)
        self.prog_post["u_hdr"].value = 0
        self.prog_post["u_bloom1"].value = 1
        self.prog_post["u_bloom2"].value = 2
        self.prog_post["u_title"].value = 3
        self.prog_post["u_title_alpha"].value = float(state.get("title_alpha", 0.0))
        self.prog_post["u_fade"].value = float(state.get("fade", 1.0))
        self.prog_post["u_exposure"].value = float(state.get("exposure", 1.15))
        self.vao_post.render(moderngl.TRIANGLE_STRIP)

        raw = self.fbo_out.read(components=3)
        img = np.frombuffer(raw, dtype=np.uint8).reshape((self.H, self.W, 3))
        return np.flipud(img)
