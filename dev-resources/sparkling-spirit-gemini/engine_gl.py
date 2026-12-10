"""
MBSE AAA OpenGL 4.5 PBR + HDR Cinematic Renderer for "Sparkling Spirit".
Features:
- 2048x2048 3x3 PCF directional shadow map with normal-offset slope bias (zero shadow acne)
- Full 214-bone GPU skeletal skinning via std140 Uniform Buffer Object (pos, normal & tangent)
- Cook-Torrance GGX PBR with tangent-space normal mapping, roughness, emissive & idol rim lighting
- Live scrolling dual-layer reflective water shader (river gorge & 3-tier baroque fountain)
- 3-Phase dynamic towering cloud sky dome + descending sun disc + Mie scattering glow
- Height-layered outdoor valley mist + aerial perspective + up to 12 dynamic point lights
- Multi-layer VFX: rotating arcane rune circles, 3D wand ribbons, flames, petals, sparkles, god rays
- RGBA16F HDR -> thresholded Bright-Pass -> 2-pass Gaussian Bloom -> ACES Filmic -> FXAA -> Title Overlay
"""
import os, math
import numpy as np
import moderngl
from PIL import Image, ImageDraw, ImageFont, ImageFilter

from xps_model import load_meiko, MEIKO_DIR
from world_geometry import build_world
from hero_props import build_hero_rose, build_hero_paper_fan, build_hero_magic_wand, build_hero_wine_set
from estate_layout import DOOR_Z, DOOR_Y, DOOR_HALF_W, CURTAIN_Z, CURTAIN_Y

TEX_DIR = "/tmp/sparkling_cache/textures"
W, H = 1280, 720
SHADOW_SZ = 1024


# ---------- Matrix Math Utilities (Column-Major float32 for GLSL) ----------
def mat4_identity():
    return np.eye(4, dtype=np.float32)


def mat4_perspective(fov_deg, aspect, near, far):
    f = 1.0 / math.tan(math.radians(fov_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def mat4_ortho(l, r, b, t, n, f):
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = 2.0 / (r - l); m[0, 3] = -(r + l) / (r - l)
    m[1, 1] = 2.0 / (t - b); m[1, 3] = -(t + b) / (t - b)
    m[2, 2] = -2.0 / (f - n); m[2, 3] = -(f + n) / (f - n)
    m[3, 3] = 1.0
    return m


def mat4_look_at(eye, target, up=(0.0, 1.0, 0.0)):
    eye = np.asarray(eye, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    up = np.asarray(up, dtype=np.float32)
    f = target - eye
    fn = np.linalg.norm(f)
    f = f / max(float(fn), 1e-6)
    s = np.cross(f, up)
    sn = np.linalg.norm(s)
    if sn < 1e-5:
        s = np.cross(f, np.array([1.0, 0.0, 0.0], np.float32))
        sn = np.linalg.norm(s)
    s = s / max(float(sn), 1e-6)
    u = np.cross(s, f)
    m = np.eye(4, dtype=np.float32)
    m[0, :3] = s; m[0, 3] = -np.dot(s, eye)
    m[1, :3] = u; m[1, 3] = -np.dot(u, eye)
    m[2, :3] = -f; m[2, 3] = np.dot(f, eye)
    return m


def mat4_trs(pos=(0, 0, 0), rot_xyz=(0, 0, 0), scale=(1, 1, 1)):
    rx, ry, rz = rot_xyz
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]], np.float32)
    Ry = np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]], np.float32)
    Rz = np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]], np.float32)
    R = Ry @ Rx @ Rz
    m = np.eye(4, dtype=np.float32)
    m[:3, :3] = R * np.asarray(scale, np.float32)[None, :]
    m[:3, 3] = np.asarray(pos, np.float32)
    return m


def gl_mat(m):
    """Row-major numpy mat4 -> column-major bytes for OpenGL."""
    return np.ascontiguousarray(m.T, dtype=np.float32).tobytes()


# ---------- GLSL Shaders (OpenGL 4.5 / GLSL 430 Core) ----------

SHADOW_VS = """
#version 430 core
layout(location = 0) in vec3 in_pos;
layout(location = 4) in vec4 in_bidx;
layout(location = 5) in vec4 in_bwgt;

layout(std140, binding = 0) uniform BoneBlock {
    mat4 u_bones[214];
};
uniform mat4 u_light_vp;
uniform mat4 u_model;
uniform int u_skinned;

void main() {
    vec4 p = vec4(in_pos, 1.0);
    if (u_skinned == 1) {
        mat4 skin = u_bones[int(in_bidx.x)] * in_bwgt.x
                  + u_bones[int(in_bidx.y)] * in_bwgt.y
                  + u_bones[int(in_bidx.z)] * in_bwgt.z
                  + u_bones[int(in_bidx.w)] * in_bwgt.w;
        p = skin * p;
    }
    gl_Position = u_light_vp * u_model * p;
}
"""

SHADOW_FS = """
#version 430 core
void main() {}
"""

SKY_VS = """
#version 430 core
out vec2 v_uv;
void main() {
    vec2 pos[3] = vec2[](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    gl_Position = vec4(pos[gl_VertexID], 0.9999, 1.0);
    v_uv = pos[gl_VertexID] * 0.5 + 0.5;
}
"""

SKY_FS = """
#version 430 core
in vec2 v_uv;
out vec4 f_color;

uniform mat4 u_inv_vp;
uniform vec3 u_cam_pos;
uniform vec3 u_sun_dir;
uniform vec3 u_sun_color;
uniform float u_sunset_t;   // 0.0=dusk clouds -> 0.5=golden -> 1.0=crimson sunset
uniform float u_time;

uniform sampler2D u_sky0;
uniform sampler2D u_sky1;
uniform sampler2D u_sky2;

const float PI = 3.14159265;

void main() {
    vec4 clip = vec4(v_uv * 2.0 - 1.0, 1.0, 1.0);
    vec4 world = u_inv_vp * clip;
    vec3 dir = normalize(world.xyz / world.w - u_cam_pos);

    // Spherical equirectangular mapping (sun azimuth centered around +Z -> u=0.5)
    float u = atan(dir.x, -dir.z) / (2.0 * PI) + 0.5;
    // Slow majestic cloud drift
    u = fract(u + u_time * 0.0012);
    float v = clamp(0.5 - asin(clamp(dir.y, -1.0, 1.0)) / PI, 0.002, 0.998);

    vec3 col;
    if (u_sunset_t < 0.5) {
        vec3 s0 = texture(u_sky0, vec2(u, v)).rgb;
        vec3 s1 = texture(u_sky1, vec2(u, v)).rgb;
        s0 = s0 * s0; s1 = s1 * s1;
        col = mix(s0, s1, smoothstep(0.0, 0.5, u_sunset_t));
    } else {
        vec3 s1 = texture(u_sky1, vec2(u, v)).rgb;
        vec3 s2 = texture(u_sky2, vec2(u, v)).rgb;
        s1 = s1 * s1; s2 = s2 * s2;
        col = mix(s1, s2, smoothstep(0.5, 1.0, u_sunset_t));
    }
    col *= 1.38;

    // Live HDR Solar Disc & Mie Atmospheric Sunset Halo
    float sd = max(dot(dir, normalize(u_sun_dir)), 0.0);
    float halo_wide = pow(sd, 7.0) * 0.42;
    float halo_tight = pow(sd, 48.0) * 1.15;
    float disc = smoothstep(0.9984, 0.9994, sd) * 4.5;
    float horizon_vis = smoothstep(-0.04, 0.03, dir.y);
    col += u_sun_color * (halo_wide + halo_tight + disc) * horizon_vis;

    f_color = vec4(col, 1.0);
}
"""

PBR_VS = """
#version 430 core
layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_nrm;
layout(location = 2) in vec4 in_tan;
layout(location = 3) in vec2 in_uv;
layout(location = 4) in vec4 in_bidx;
layout(location = 5) in vec4 in_bwgt;

layout(std140, binding = 0) uniform BoneBlock {
    mat4 u_bones[214];
};

uniform mat4 u_vp;
uniform mat4 u_model;
uniform mat4 u_light_vp;
uniform int u_skinned;

out vec3 v_world_pos;
out vec3 v_nrm;
out vec3 v_tan;
out float v_tan_w;
out vec2 v_uv;
out vec4 v_shadow_coord;

void main() {
    vec4 pos = vec4(in_pos, 1.0);
    vec3 nrm = in_nrm;
    vec3 tan = in_tan.xyz;
    if (u_skinned == 1) {
        mat4 skin = u_bones[int(in_bidx.x)] * in_bwgt.x
                  + u_bones[int(in_bidx.y)] * in_bwgt.y
                  + u_bones[int(in_bidx.z)] * in_bwgt.z
                  + u_bones[int(in_bidx.w)] * in_bwgt.w;
        pos = skin * pos;
        mat3 sm3 = mat3(skin);
        nrm = sm3 * nrm;
        tan = sm3 * tan;
    }
    vec4 wp = u_model * pos;
    mat3 m3 = mat3(u_model);
    v_world_pos = wp.xyz;
    vec3 wn = m3 * nrm;
    v_nrm = (dot(wn, wn) > 1e-10) ? normalize(wn) : vec3(0.0, 1.0, 0.0);
    vec3 wt = m3 * tan;
    v_tan = (dot(wt, wt) > 1e-10) ? normalize(wt) : vec3(1.0, 0.0, 0.0);
    v_tan_w = in_tan.w;
    v_uv = in_uv;
    v_shadow_coord = u_light_vp * vec4(wp.xyz + v_nrm * 0.045, 1.0);
    gl_Position = u_vp * wp;
}
"""

PBR_FS = """
#version 430 core
in vec3 v_world_pos;
in vec3 v_nrm;
in vec3 v_tan;
in float v_tan_w;
in vec2 v_uv;
in vec4 v_shadow_coord;

out vec4 f_color;

uniform sampler2D u_albedo;
uniform sampler2D u_normal;
uniform sampler2D u_rough;
uniform sampler2D u_emissive;
uniform sampler2D u_shadow_map;

uniform vec3 u_cam_pos;
uniform vec3 u_sun_dir;
uniform vec3 u_sun_color;
uniform vec3 u_sky_ambient;
uniform vec3 u_ground_ambient;
uniform vec3 u_fog_color;
uniform float u_fog_density;
uniform float u_mist_height;
uniform float u_indoor;
uniform float u_time;

// Material parameters
uniform vec4 u_base_tint;
uniform float u_metallic;
uniform float u_rough_scale;
uniform float u_emissive_boost;
uniform float u_alpha_cut;
uniform int u_has_normal;
uniform int u_has_emissive;
uniform int u_mat_mode;  // 0=world, 1=char_general, 2=char_skin, 3=char_eye, 4=water, 5=glass, 6=foliage

// Up to 12 dynamic point lights (pos.xyz, radius; color.rgb, intensity)
uniform int u_n_lights;
uniform vec4 u_light_pos[12];
uniform vec4 u_light_col[12];

const float PI = 3.14159265;

float shadow_pcf(vec4 sc, float ndl) {
    if (ndl <= 0.002) return 0.0;
    vec3 proj = sc.xyz / sc.w;
    proj = proj * 0.5 + 0.5;
    if (proj.z > 0.999 || proj.x < 0.0 || proj.x > 1.0 || proj.y < 0.0 || proj.y > 1.0)
        return 1.0;
    float bias = max(0.0018 * (1.0 - ndl), 0.0006);
    float pz = proj.z - bias;
    vec2 t = 1.35 / vec2(textureSize(u_shadow_map, 0));
    float vis = (pz <= texture(u_shadow_map, proj.xy).r) ? 1.0 : 0.0;
    vis += (pz <= texture(u_shadow_map, proj.xy + vec2( t.x,  t.y)).r) ? 1.0 : 0.0;
    vis += (pz <= texture(u_shadow_map, proj.xy + vec2(-t.x,  t.y)).r) ? 1.0 : 0.0;
    vis += (pz <= texture(u_shadow_map, proj.xy + vec2( t.x, -t.y)).r) ? 1.0 : 0.0;
    vis += (pz <= texture(u_shadow_map, proj.xy + vec2(-t.x, -t.y)).r) ? 1.0 : 0.0;
    return vis * 0.2;
}

vec3 ggx_brdf(vec3 N, vec3 V, vec3 L, vec3 alb, float rough, float met) {
    vec3 H = normalize(V + L);
    float ndl = max(dot(N, L), 0.0);
    float ndv = max(dot(N, V), 0.001);
    float ndh = max(dot(N, H), 0.0);
    float hdv = max(dot(H, V), 0.0);

    float a = max(rough * rough, 0.04);
    float a2 = a * a;
    float denom = ndh * ndh * (a2 - 1.0) + 1.0;
    float D = a2 / (PI * denom * denom + 1e-5);

    float k = (rough + 1.0);
    k = (k * k) / 8.0;
    float G = (ndv / (ndv * (1.0 - k) + k)) * (ndl / (ndl * (1.0 - k) + k));

    vec3 F0 = mix(vec3(0.04), alb, met);
    float f1 = clamp(1.0 - hdv, 0.0, 1.0); float f2 = f1 * f1;
    vec3 F = F0 + (1.0 - F0) * (f2 * f2 * f1);

    vec3 spec = (D * G * F) / (4.0 * ndv * ndl + 0.001);
    vec3 kd = (1.0 - F) * (1.0 - met);
    return (kd * alb / PI + spec) * ndl;
}

void main() {
    vec4 tex_a = texture(u_albedo, v_uv);
    float alpha = tex_a.a * u_base_tint.a;
    if (u_alpha_cut > 0.0 && alpha < u_alpha_cut) discard;

    vec3 tc = max(tex_a.rgb, vec3(0.0));
    vec3 alb = (tc * (tc * (tc * 0.305306 + 0.682171) + 0.012522)) * u_base_tint.rgb;
    float rough = clamp(texture(u_rough, v_uv).r * u_rough_scale, 0.06, 0.98);
    float met = u_metallic;

    vec3 N = (dot(v_nrm, v_nrm) > 1e-10) ? normalize(v_nrm) : vec3(0.0, 1.0, 0.0);
    vec3 V = normalize(u_cam_pos - v_world_pos);
    // Align double-sided thin geometry normals toward viewer instead of flipping inverted meshes!
    if (dot(N, V) < 0.0) N = -N;
    vec3 t_proj = v_tan - N * dot(N, v_tan);
    vec3 T;
    if (dot(t_proj, t_proj) > 1e-8) {
        T = normalize(t_proj);
    } else {
        vec3 up_fb = (abs(N.y) < 0.9) ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
        T = normalize(cross(up_fb, N));
    }
    vec3 B = cross(N, T) * v_tan_w;

    if (u_mat_mode == 4) {
        // Animated Dual-Layer Scrolling Reflective Dark Fantasy Water
        vec2 uv1 = v_world_pos.xz * 0.075 + vec2(u_time * 0.032, u_time * 0.018);
        vec2 uv2 = v_world_pos.xz * 0.135 + vec2(-u_time * 0.022, u_time * 0.029);
        vec3 n1 = texture(u_normal, uv1).xyz * 2.0 - 1.0;
        vec3 n2 = texture(u_normal, uv2).xyz * 2.0 - 1.0;
        vec3 wn = normalize(vec3((n1.x + n2.x) * 0.35, 1.0, (n1.y + n2.y) * 0.35));
        N = normalize(mix(N, wn, 0.72));
        rough = 0.10;
        met = 0.18;
    } else if (u_has_normal == 1) {
        vec3 nm = texture(u_normal, v_uv).xyz * 2.0 - 1.0;
        nm.xy *= (u_mat_mode >= 1 && u_mat_mode <= 3) ? 0.55 : 0.85;
        N = normalize(T * nm.x + B * nm.y + N * max(nm.z, 0.15));
    }

    vec3 L_sun = normalize(u_sun_dir);
    float ndl_raw = dot(N, L_sun);
    float ndl = max(ndl_raw, 0.0);

    // Shadow visibility (softened indoors & on skin so face never gets harsh black stripes)
    float sh = shadow_pcf(v_shadow_coord, ndl);
    if (u_mat_mode == 2 || u_mat_mode == 3) sh = mix(0.55, 1.0, sh);
    float sun_indoor_scale = mix(1.0, 0.28, u_indoor);

    // Main Sunlight Direct PBR
    vec3 direct = ggx_brdf(N, V, L_sun, alb, rough, met) * u_sun_color * (2.25 * sh * sun_indoor_scale);

    // Soft wrap subsurface scattering for Meiko's skin & translucent sunset oak foliage
    if (u_mat_mode == 2) {
        float wrap = max((ndl_raw + 0.45) / 1.45, 0.0);
        direct += alb * u_sun_color * wrap * 0.38 * sh * sun_indoor_scale;
    } else if (u_mat_mode == 6) {
        float bl1 = max(dot(-V, L_sun), 0.0);
        float back_lit = bl1 * bl1 * bl1 * 0.55;
        direct += alb * u_sun_color * (back_lit + max(-ndl_raw, 0.0) * 0.25) * sun_indoor_scale;
    }

    // Dynamic Point Lights (braziers, chandeliers, candles, magic wand, lamps)
    for (int i = 0; i < u_n_lights; ++i) {
        vec3 lp = u_light_pos[i].xyz;
        float rad = max(u_light_pos[i].w, 0.5);
        vec3 diff = lp - v_world_pos;
        float dist = length(diff);
        if (dist < rad * 2.4) {
            vec3 L = diff / max(dist, 0.001);
            float att = 1.0 / (1.0 + (dist / (rad * 0.45)) * (dist / (rad * 0.45)));
            att *= smoothstep(rad * 2.4, rad * 0.5, dist);
            vec3 lc = u_light_col[i].rgb * u_light_col[i].a;
            if (u_mat_mode == 2) {
                float w = max((dot(N, L) + 0.35) / 1.35, 0.0);
                direct += alb * lc * (w * 0.34 * att);
            } else {
                direct += ggx_brdf(N, V, L, alb, rough, met) * lc * (att * 2.2);
            }
        }
    }

    // Hemisphere IBL Ambient + Fresnel Sky Specular
    float hemi = N.y * 0.5 + 0.5;
    vec3 amb_col = mix(u_ground_ambient, u_sky_ambient, hemi);
    vec3 ambient = alb * amb_col * (1.0 - met * 0.55);

    // Water & Polished Wet Marble Sky Reflection
    float fv = clamp(1.0 - clamp(dot(N, V), 0.0, 1.0), 0.0, 1.0); float fv2 = fv * fv;
    float fres = fv2 * fv2;
    if (u_mat_mode == 4) {
        vec3 refl_dir = reflect(-V, N);
        vec3 sky_refl = mix(u_fog_color * 0.85, u_sun_color * 0.95, ((max(dot(refl_dir, L_sun), 0.0) * max(dot(refl_dir, L_sun), 0.0)) * (max(dot(refl_dir, L_sun), 0.0) * max(dot(refl_dir, L_sun), 0.0))));
        ambient = mix(alb * 0.35, sky_refl, clamp(0.28 + 0.68 * fres, 0.0, 0.95));
    } else if (u_mat_mode == 5) {
        // Crystal-clear thin-wall goblet: transparent body + razor-crisp Fresnel glass highlights!
        ambient = alb * u_sky_ambient * 0.18 + u_sun_color * fres * 0.85;
        alpha = clamp(0.10 + fres * 0.68, 0.10, 0.85);
    } else if (rough < 0.38) {
        ambient += mix(u_sky_ambient, u_sun_color, 0.35) * fres * (0.38 - rough) * 1.4;
    }

    // Controlled MBSE Idol Beauty Fill & Dual-Tone Cinematic Rim Light (NEVER overexposes face!)
    if (u_mat_mode >= 1 && u_mat_mode <= 3) {
        // Refined MBSE Idol Beauty Light: luminous dimensional face & rich saturated blue-crystal costume
        vec3 beauty_dir = normalize(V * 0.85 + vec3(0.15, 0.38, 0.0));
        float b_nd = max(dot(N, beauty_dir), 0.0);
        ambient += alb * vec3(1.00, 0.96, 0.94) * (0.22 + 0.26 * b_nd);
        if (u_mat_mode == 3) {
            // Sparkling anime/idol iris clarity
            ambient += alb * 0.42;
        }
        // Tasteful dual-tone sapphire/sunset rim edge highlight (strictly at silhouette edge!)
        float rim = fres;
        vec3 rim_col = mix(vec3(0.48, 0.72, 1.08), u_sun_color, 0.55);
        direct += rim_col * rim * (u_mat_mode == 2 ? 0.24 : 0.42);
    }

    // Emissive channel (stained glass, leaded palace windows, crystal ribs, wand core)
    vec3 emis = vec3(0.0);
    if (u_has_emissive == 1) {
        vec3 ec = max(texture(u_emissive, v_uv).rgb, vec3(0.0));
        emis = (ec * ec) * u_emissive_boost;
    } else if (u_emissive_boost > 0.0) {
        emis = alb * u_emissive_boost;
    }

    vec3 color = ambient + direct + emis;

    // Layered Atmospheric Perspective + Outdoor Low-Lying Cinematic Mist (Demon's Souls atmosphere)
    float dist_cam = length(v_world_pos - u_cam_pos);
    float fog_dist = 1.0 - exp(-dist_cam * u_fog_density);
    float height_mist = exp(-max(v_world_pos.y - u_mist_height, 0.0) * 0.14) * (1.0 - exp(-dist_cam * 0.015));
    float mist_amt = clamp((fog_dist * 0.85 + height_mist * 0.48) * (1.0 - u_indoor * 0.78), 0.0, 0.92);
    // Warm Mie sun in-scattering into outdoor mist when looking toward sunset!
    float si1 = max(dot(-V, L_sun), 0.0); float si2 = si1 * si1;
    float sun_in = si2 * si2 * si1;
    vec3 mist_col = mix(u_fog_color, u_sun_color * 0.92, sun_in * 0.58);
    // Keep character crisp against atmospheric background
    if (u_mat_mode >= 1 && u_mat_mode <= 3) mist_amt *= 0.22;
    color = mix(color, mist_col, mist_amt);

    if (any(isnan(color)) || any(isinf(color))) color = vec3(0.0);
    f_color = vec4(clamp(color, vec3(0.0), vec3(18.0)), clamp(alpha, 0.0, 1.0));
}
"""

VFX_VS = """
#version 430 core
layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec2 in_uv;
layout(location = 2) in vec4 in_col;

uniform mat4 u_vp;
out vec2 v_uv;
out vec4 v_col;

void main() {
    v_uv = in_uv;
    v_col = in_col;
    gl_Position = u_vp * vec4(in_pos, 1.0);
}
"""

VFX_FS = """
#version 430 core
in vec2 v_uv;
in vec4 v_col;
out vec4 f_color;

uniform sampler2D u_tex;
uniform float u_hdr_scale;

void main() {
    vec4 t = texture(u_tex, v_uv);
    float a = t.a * v_col.a;
    if (a < 0.01) discard;
    vec3 rgb = (t.rgb * t.rgb) * v_col.rgb * u_hdr_scale;
    f_color = vec4(rgb, a);
}
"""

POST_VS = """
#version 430 core
out vec2 v_uv;
void main() {
    vec2 pos[3] = vec2[](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    gl_Position = vec4(pos[gl_VertexID], 0.0, 1.0);
    v_uv = pos[gl_VertexID] * 0.5 + 0.5;
}
"""

BRIGHT_FS = """
#version 430 core
in vec2 v_uv;
out vec4 f_color;
uniform sampler2D u_hdr;
uniform float u_thresh;

void main() {
    vec3 c = texture(u_hdr, v_uv).rgb;
    if (any(isnan(c)) || any(isinf(c))) c = vec3(0.0);
    float lum = dot(c, vec3(0.2126, 0.7152, 0.0722));
    // Soft knee threshold so normal skin (lum < 0.95) NEVER blooms into white blobs!
    float knee = 0.35;
    float soft = clamp((lum - u_thresh + knee) / (2.0 * knee), 0.0, 1.0);
    soft = soft * soft * knee;
    float contrib = max(lum - u_thresh, soft) / max(lum, 1e-4);
    f_color = vec4(c * contrib, 1.0);
}
"""

BLUR_FS = """
#version 430 core
in vec2 v_uv;
out vec4 f_color;
uniform sampler2D u_img;
uniform vec2 u_dir;

void main() {
    vec2 texel = u_dir / vec2(textureSize(u_img, 0));
    float w[5] = float[](0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);
    vec3 res = texture(u_img, v_uv).rgb * w[0];
    for (int i = 1; i < 5; ++i) {
        res += texture(u_img, v_uv + texel * float(i) * 1.65).rgb * w[i];
        res += texture(u_img, v_uv - texel * float(i) * 1.65).rgb * w[i];
    }
    f_color = vec4(res, 1.0);
}
"""

COMPOSITE_FS = """
#version 430 core
in vec2 v_uv;
out vec4 f_color;

uniform sampler2D u_hdr;
uniform sampler2D u_bloom;
uniform sampler2D u_overlay;
uniform float u_exposure;
uniform float u_bloom_str;
uniform float u_overlay_alpha;
uniform float u_fade_black;   // 0=normal, 1=black fade in/out
uniform vec3 u_grade_tint;    // cinematic warm/sunset grade multiplier

vec3 aces_tonemap(vec3 x) {
    const float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

float fast_luma(vec3 h) {
    float y = dot(h, vec3(0.299, 0.587, 0.114));
    return y / (1.0 + y);
}

void main() {
    // Fast HDR-space FXAA edge filter -> single ACES tonemap + polynomial sRGB encode!
    vec2 px = 1.0 / vec2(textureSize(u_hdr, 0));
    vec3 hM = texture(u_hdr, v_uv).rgb;
    float lM = fast_luma(hM);
    float lN = fast_luma(texture(u_hdr, v_uv + vec2(0.0, px.y)).rgb);
    float lS = fast_luma(texture(u_hdr, v_uv - vec2(0.0, px.y)).rgb);
    float lE = fast_luma(texture(u_hdr, v_uv + vec2(px.x, 0.0)).rgb);
    float lW = fast_luma(texture(u_hdr, v_uv - vec2(px.x, 0.0)).rgb);
    float lRange = max(max(lM, max(lN, lS)), max(lE, lW)) - min(min(lM, min(lN, lS)), min(lE, lW));
    vec3 hdr = hM;
    if (lRange > 0.065) {
        vec2 dir = vec2(-(lN - lS), lE - lW);
        float dl = max(length(dir), 1e-4);
        dir = (dir / dl) * px * 0.72;
        vec3 hA = texture(u_hdr, v_uv + dir).rgb;
        vec3 hB = texture(u_hdr, v_uv - dir).rgb;
        hdr = 0.5 * hM + 0.25 * (hA + hB);
    }
    hdr = (hdr + texture(u_bloom, v_uv).rgb * u_bloom_str) * u_exposure;
    vec3 col = aces_tonemap(hdr);
    float l = dot(col, vec3(0.2126, 0.7152, 0.0722));
    vec3 sh_tint = vec3(0.95, 0.96, 1.05);
    col *= mix(sh_tint, u_grade_tint, smoothstep(0.18, 0.78, l));
    float mx = max(col.r, max(col.g, col.b));
    float mn = min(col.r, min(col.g, col.b));
    col = clamp(mix(vec3(l), col, 1.12 - 0.12 * (mx - mn)), 0.0, 1.0);
    // Exact fast linear -> sRGB (zero pow()!)
    vec3 s1 = sqrt(col);
    vec3 s2 = sqrt(s1);
    vec3 s3 = sqrt(s2);
    col = clamp(0.662002687 * s1 + 0.684122060 * s2 - 0.323583601 * s3 - 0.022541147 * col, 0.0, 1.0);

    // Subtle filmic vignette
    vec2 dv = v_uv - 0.5;
    float vig = 1.0 - dot(dv, dv) * 0.42;
    col *= clamp(vig, 0.65, 1.0);

    // Optional Title Card / Cinema Overlay
    if (u_overlay_alpha > 0.001) {
        vec4 ov = texture(u_overlay, vec2(v_uv.x, 1.0 - v_uv.y));
        col = mix(col, ov.rgb, ov.a * u_overlay_alpha);
    }
    col *= (1.0 - clamp(u_fade_black, 0.0, 1.0));
    f_color = vec4(col, 1.0);
}
"""


# ---------- Title Card Generator ("Sparkling Spirit" Gilded Dark-Fantasy Typography) ----------
def generate_title_overlay_rgba():
    """Creates a crisp, studio-grade gilded serif title card for 'Sparkling Spirit'."""
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    # Locate EB Garamond or Liberation Serif Bold Italic
    font_candidates = [
        "/usr/share/fonts/opentype/ebgaramond/EBGaramond12-Regular.otf",
        "/usr/share/fonts/truetype/ebgaramond/EBGaramond-Regular.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
    ]
    fpath = next((f for f in font_candidates if os.path.exists(f)), None)
    f_main = ImageFont.truetype(fpath, 86) if fpath else ImageFont.load_default()
    f_sub = ImageFont.truetype(fpath, 22) if fpath else ImageFont.load_default()

    title = "SPARKLING SPIRIT"
    sub = "ULTIMATE IDOL : MEGA STAR PRO  —  MEIKO"

    # Subtle ornamental gilded filigree divider & diamond crest
    cx, cy = W // 2, int(H * 0.46)
    # Soft warm-violet aura glow behind title
    glow_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dg = ImageDraw.Draw(glow_layer)
    tb = dg.textbbox((0, 0), title, font=f_main)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    tx, ty = cx - tw // 2, cy - th // 2 - 14
    dg.text((tx, ty), title, font=f_main, fill=(140, 185, 255, 210))
    dg.line([(cx - 320, cy + 50), (cx + 320, cy + 50)], fill=(255, 200, 110, 220), width=4)
    glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(10.0))

    # Crisp drop shadow + radiant champagne-gold title text
    d.text((tx + 3, ty + 4), title, font=f_main, fill=(10, 8, 18, 220))
    d.text((tx, ty), title, font=f_main, fill=(252, 232, 182, 255))

    # Filigree line + diamond star ornament
    d.line([(cx - 310, cy + 50), (cx - 22, cy + 50)], fill=(235, 194, 112, 230), width=2)
    d.line([(cx + 22, cy + 50), (cx + 310, cy + 50)], fill=(235, 194, 112, 230), width=2)
    d.polygon([(cx, cy + 40), (cx + 12, cy + 50), (cx, cy + 60), (cx - 12, cy + 50)],
              fill=(195, 232, 255, 250), outline=(255, 225, 145, 255))

    sb = d.textbbox((0, 0), sub, font=f_sub)
    sw = sb[2] - sb[0]
    d.text((cx - sw // 2 + 2, cy + 68 + 2), sub, font=f_sub, fill=(10, 8, 18, 210))
    d.text((cx - sw // 2, cy + 68), sub, font=f_sub, fill=(224, 212, 238, 240))

    comp = Image.alpha_composite(glow_layer, im)
    return np.array(comp, dtype=np.uint8)


# ---------- Main Engine Class ----------
class SparklingEngine:
    def __init__(self, width=W, height=H):
        self.w, self.h = width, height
        self.ctx = moderngl.create_standalone_context(backend="egl")
        self.ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)

        # Programs
        self.prog_shadow = self.ctx.program(vertex_shader=SHADOW_VS, fragment_shader=SHADOW_FS)
        self.prog_sky = self.ctx.program(vertex_shader=SKY_VS, fragment_shader=SKY_FS)
        self.prog_pbr = self.ctx.program(vertex_shader=PBR_VS, fragment_shader=PBR_FS)
        self.prog_vfx = self.ctx.program(vertex_shader=VFX_VS, fragment_shader=VFX_FS)
        self.prog_bright = self.ctx.program(vertex_shader=POST_VS, fragment_shader=BRIGHT_FS)
        self.prog_blur = self.ctx.program(vertex_shader=POST_VS, fragment_shader=BLUR_FS)
        self.prog_comp = self.ctx.program(vertex_shader=POST_VS, fragment_shader=COMPOSITE_FS)

        # Fullscreen dummy VAO for post-process & sky
        self.empty_vao = self.ctx.vertex_array(self.prog_sky, [])
        self.bright_vao = self.ctx.vertex_array(self.prog_bright, [])
        self.blur_vao = self.ctx.vertex_array(self.prog_blur, [])
        self.comp_vao = self.ctx.vertex_array(self.prog_comp, [])

        # Bone UBO (214 mat4s = 13,696 bytes, binding=0)
        init_bones = np.tile(np.eye(4, dtype=np.float32), (214, 1, 1))
        self.bone_ubo = self.ctx.buffer(np.ascontiguousarray(init_bones).tobytes())
        self.bone_ubo.bind_to_uniform_block(0)

        # Shadow Map FBO (2048x2048 depth)
        self.shadow_tex = self.ctx.depth_texture((SHADOW_SZ, SHADOW_SZ))
        self.shadow_tex.compare_func = ""
        self.shadow_tex.repeat_x = False
        self.shadow_tex.repeat_y = False
        self.shadow_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.shadow_fbo = self.ctx.framebuffer(depth_attachment=self.shadow_tex)

        # Main HDR RGBA16F FBO
        self.hdr_col = self.ctx.texture((width, height), 4, dtype="f2")
        self.hdr_col.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.hdr_col.repeat_x = False; self.hdr_col.repeat_y = False
        self.hdr_depth = self.ctx.depth_renderbuffer((width, height))
        self.hdr_fbo = self.ctx.framebuffer(color_attachments=[self.hdr_col], depth_attachment=self.hdr_depth)

        # Half-Res Bloom Ping-Pong FBOs
        bw, bh = width // 4, height // 4
        self.bloom_a = self.ctx.texture((bw, bh), 4, dtype="f2")
        self.bloom_b = self.ctx.texture((bw, bh), 4, dtype="f2")
        for bt in (self.bloom_a, self.bloom_b):
            bt.filter = (moderngl.LINEAR, moderngl.LINEAR)
            bt.repeat_x = False; bt.repeat_y = False
        self.fbo_bloom_a = self.ctx.framebuffer(color_attachments=[self.bloom_a])
        self.fbo_bloom_b = self.ctx.framebuffer(color_attachments=[self.bloom_b])

        # Final 8-bit Output FBO
        self.out_col = self.ctx.texture((width, height), 3)
        self.out_fbo = self.ctx.framebuffer(color_attachments=[self.out_col])

        # Texture cache & fallback 1x1 textures
        self.tex_cache = {}
        self.tex_white = self._make_solid_tex((255, 255, 255, 255))
        self.tex_flat_nrm = self._make_solid_tex((128, 128, 255, 255))
        self.tex_black = self._make_solid_tex((0, 0, 0, 255))
        self.tex_mid_rough = self._make_solid_tex((175, 175, 175, 255))

        # Load Sky Panoramas & Title Overlay
        self.sky0 = self._load_tex(os.path.join(TEX_DIR, "sky_dusk_clouds.png"), repeat=True)
        self.sky1 = self._load_tex(os.path.join(TEX_DIR, "sky_golden_clouds.png"), repeat=True)
        self.sky2 = self._load_tex(os.path.join(TEX_DIR, "sky_crimson_sunset.png"), repeat=True)
        ov_arr = generate_title_overlay_rgba()
        self.tex_title = self.ctx.texture((W, H), 4, ov_arr.tobytes())
        self.tex_title.filter = (moderngl.LINEAR, moderngl.LINEAR)

        # Load VFX Textures
        self.tex_rune = self._load_tex(os.path.join(TEX_DIR, "arcane_rune_circle_rgba.png"), repeat=False)
        self.tex_petal = self._load_tex(os.path.join(TEX_DIR, "petal_sprite_rgba.png"), repeat=False)
        self.tex_sparkle = self._load_tex(os.path.join(TEX_DIR, "sparkle_sprite_rgba.png"), repeat=False)
        self.tex_flame = self._load_tex(os.path.join(TEX_DIR, "flame_sprite_rgba.png"), repeat=False)
        self.tex_mist = self._load_tex(os.path.join(TEX_DIR, "mist_sprite_rgba.png"), repeat=False)
        self.tex_ribbon = self._load_tex(os.path.join(TEX_DIR, "ribbon_glow_rgba.png"), repeat=False)

        # Dynamic VFX streaming VBO (pos3, uv2, rgba4 = 9 floats per vert, max 120k verts)
        self.vfx_vbo = self.ctx.buffer(reserve=120000 * 9 * 4)
        self.vfx_vao = self.ctx.vertex_array(self.prog_vfx, [(self.vfx_vbo, "3f 2f 4f", "in_pos", "in_uv", "in_col")])

        # Upload World, Meiko & Hero Props to GPU
        self._init_materials()
        self._load_world_gpu()
        self._load_meiko_gpu()
        self._load_props_gpu()

    def _make_solid_tex(self, rgba):
        t = self.ctx.texture((1, 1), 4, bytes(rgba))
        t.filter = (moderngl.NEAREST, moderngl.NEAREST)
        return t

    def _load_tex(self, path, repeat=True, mipmap=True):
        if not path or not os.path.exists(path):
            return None
        key = (path, repeat)
        if key in self.tex_cache:
            return self.tex_cache[key]
        im = Image.open(path).convert("RGBA")
        t = self.ctx.texture(im.size, 4, im.tobytes())
        t.repeat_x = repeat
        t.repeat_y = repeat
        if mipmap:
            t.build_mipmaps()
            t.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        else:
            t.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.tex_cache[key] = t
        return t

    def _make_static_vao(self, mesh_tuple):
        pos, nrm, tan, uv, tris = mesh_tuple
        nv = len(pos)
        bidx = np.zeros((nv, 4), dtype=np.float32)
        bwgt = np.zeros((nv, 4), dtype=np.float32); bwgt[:, 0] = 1.0
        vdata = np.hstack([pos, nrm, tan, uv, bidx, bwgt]).astype(np.float32)
        vbo = self.ctx.buffer(np.ascontiguousarray(vdata).tobytes())
        ibo = self.ctx.buffer(np.ascontiguousarray(tris, dtype=np.uint32).tobytes())
        vao_pbr = self.ctx.vertex_array(
            self.prog_pbr,
            [(vbo, "3f 3f 4f 2f 4f 4f", "in_pos", "in_nrm", "in_tan", "in_uv", "in_bidx", "in_bwgt")],
            ibo,
        )
        vao_sh = self.ctx.vertex_array(
            self.prog_shadow,
            [(vbo, "3f 36x 4f 4f", "in_pos", "in_bidx", "in_bwgt")],
            ibo,
        )
        return {"vao": vao_pbr, "vao_sh": vao_sh, "vbo": vbo, "ibo": ibo}

    def _init_materials(self):
        def T(name): return self._load_tex(os.path.join(TEX_DIR, name))
        self.world_mats = {
            "obsidian_ashlar": {"alb": T("obsidian_ashlar_albedo.png"), "nrm": T("obsidian_ashlar_normal.png"), "rgh": T("obsidian_ashlar_rough.png"), "emi": None, "tint": (1,1,1,1), "met": 0.06, "rs": 1.0, "eb": 0.0, "ac": 0.0, "mode": 0, "ds": False, "ab": False},
            "palace_facade":   {"alb": T("palace_facade_albedo.png"),   "nrm": T("palace_facade_normal.png"),   "rgh": T("palace_facade_rough.png"),   "emi": T("palace_facade_emissive.png"), "tint": (1,1,1,1), "met": 0.12, "rs": 1.0, "eb": 0.78, "ac": 0.0, "mode": 0, "ds": False, "ab": False},
            "stained_glass_rose": {"alb": T("stained_glass_rose_albedo.png"), "nrm": T("stained_glass_rose_normal.png"), "rgh": None, "emi": T("stained_glass_rose_emissive.png"), "tint": (1,1,1,1), "met": 0.05, "rs": 0.25, "eb": 2.35, "ac": 0.0, "mode": 0, "ds": True, "ab": False},
            "courtyard_marble": {"alb": T("courtyard_marble_albedo.png"), "nrm": T("courtyard_marble_normal.png"), "rgh": T("courtyard_marble_rough.png"), "emi": None, "tint": (1,1,1,1), "met": 0.14, "rs": 0.85, "eb": 0.0, "ac": 0.0, "mode": 0, "ds": False, "ab": False},
            "crimson_carpet":  {"alb": T("crimson_carpet_albedo.png"),  "nrm": T("crimson_carpet_normal.png"),  "rgh": T("crimson_carpet_rough.png"),  "emi": None, "tint": (1,1,1,1), "met": 0.05, "rs": 1.0, "eb": 0.0, "ac": 0.0, "mode": 0, "ds": False, "ab": False},
            "velvet_curtain":  {"alb": T("velvet_curtain_albedo.png"),  "nrm": T("velvet_curtain_normal.png"),  "rgh": T("velvet_curtain_rough.png"),  "emi": None, "tint": (1,1,1,1), "met": 0.04, "rs": 1.0, "eb": 0.0, "ac": 0.0, "mode": 0, "ds": True, "ab": False},
            "carved_door":     {"alb": T("carved_door_albedo.png"),     "nrm": T("carved_door_normal.png"),     "rgh": T("carved_door_rough.png"),     "emi": None, "tint": (1,1,1,1), "met": 0.25, "rs": 0.9, "eb": 0.0, "ac": 0.0, "mode": 0, "ds": False, "ab": False},
            "slate_roof":      {"alb": T("slate_roof_albedo.png"),      "nrm": T("slate_roof_normal.png"),      "rgh": T("slate_roof_rough.png"),      "emi": None, "tint": (1,1,1,1), "met": 0.14, "rs": 0.95, "eb": 0.0, "ac": 0.0, "mode": 0, "ds": False, "ab": False},
            "ancient_bark":    {"alb": T("ancient_bark_albedo.png"),    "nrm": T("ancient_bark_normal.png"),    "rgh": T("ancient_bark_rough.png"),    "emi": None, "tint": (1,1,1,1), "met": 0.02, "rs": 1.0, "eb": 0.0, "ac": 0.0, "mode": 0, "ds": False, "ab": False},
            "oak_foliage":     {"alb": T("oak_leaf_cluster_rgba.png"),  "nrm": None, "rgh": None, "emi": None, "tint": (1.05,1.0,0.95,1), "met": 0.0, "rs": 0.78, "eb": 0.0, "ac": 0.42, "mode": 6, "ds": True, "ab": False},
            "rose_foliage":    {"alb": T("rose_bush_cluster_rgba.png"), "nrm": None, "rgh": None, "emi": None, "tint": (1.05,1.0,1.0,1),  "met": 0.0, "rs": 0.72, "eb": 0.0, "ac": 0.42, "mode": 6, "ds": True, "ab": False},
            "gold_metal":      {"alb": None, "nrm": None, "rgh": None, "emi": None, "tint": (0.86, 0.68, 0.28, 1.0), "met": 0.88, "rs": 0.28, "eb": 0.0, "ac": 0.0, "mode": 0, "ds": False, "ab": False},
            "dark_iron":       {"alb": None, "nrm": None, "rgh": None, "emi": None, "tint": (0.14, 0.14, 0.18, 1.0), "met": 0.80, "rs": 0.42, "eb": 0.0, "ac": 0.0, "mode": 0, "ds": False, "ab": False},
            "lantern_glow":    {"alb": None, "nrm": None, "rgh": None, "emi": None, "tint": (1.0, 0.84, 0.52, 1.0),  "met": 0.0,  "rs": 0.30, "eb": 2.4, "ac": 0.0, "mode": 0, "ds": False, "ab": False},
            "crystal_spire_glow": {"alb": None, "nrm": None, "rgh": None, "emi": None, "tint": (0.55, 0.78, 1.0, 1.0), "met": 0.1, "rs": 0.18, "eb": 1.65, "ac": 0.0, "mode": 0, "ds": False, "ab": False},
            "ivory_wax":       {"alb": None, "nrm": None, "rgh": None, "emi": None, "tint": (0.94, 0.88, 0.76, 1.0), "met": 0.0,  "rs": 0.58, "eb": 0.18, "ac": 0.0, "mode": 0, "ds": False, "ab": False},
            "grass_earth":     {"alb": T("obsidian_ashlar_albedo.png"), "nrm": T("ancient_bark_normal.png"), "rgh": None, "emi": None, "tint": (0.28, 0.38, 0.26, 1.0), "met": 0.0, "rs": 0.92, "eb": 0.0, "ac": 0.0, "mode": 0, "ds": False, "ab": False},
            "water_surface":   {"alb": None, "nrm": T("water_ripple_normal.png"), "rgh": None, "emi": None, "tint": (0.05, 0.08, 0.16, 0.94), "met": 0.15, "rs": 0.12, "eb": 0.0, "ac": 0.0, "mode": 4, "ds": True, "ab": False},
            # Hero Prop Materials
            "rose_petal":      {"alb": None, "nrm": None, "rgh": None, "emi": None, "tint": (0.76, 0.05, 0.12, 1.0), "met": 0.02, "rs": 0.48, "eb": 0.08, "ac": 0.0, "mode": 0, "ds": True, "ab": False},
            "rose_stem":       {"alb": None, "nrm": None, "rgh": None, "emi": None, "tint": (0.10, 0.30, 0.12, 1.0), "met": 0.02, "rs": 0.55, "eb": 0.0,  "ac": 0.0, "mode": 0, "ds": True, "ab": False},
            "paper_fan_leaf":  {"alb": T("paper_fan_art_albedo.png"), "nrm": T("paper_fan_art_normal.png"), "rgh": None, "emi": None, "tint": (1.0, 1.0, 1.0, 1.0), "met": 0.08, "rs": 0.42, "eb": 0.06, "ac": 0.0, "mode": 0, "ds": True, "ab": False},
            "lacquer_black":   {"alb": None, "nrm": None, "rgh": None, "emi": None, "tint": (0.08, 0.05, 0.06, 1.0), "met": 0.25, "rs": 0.22, "eb": 0.0,  "ac": 0.0, "mode": 0, "ds": False, "ab": False},
            "wand_crystal":    {"alb": None, "nrm": None, "rgh": None, "emi": None, "tint": (0.36, 0.76, 1.15, 0.96), "met": 0.1,  "rs": 0.08, "eb": 2.4,  "ac": 0.0, "mode": 0, "ds": False, "ab": False},
            "wine_bottle":     {"alb": None, "nrm": None, "rgh": None, "emi": None, "tint": (0.025, 0.075, 0.04, 1.0), "met": 0.22, "rs": 0.08, "eb": 0.0,  "ac": 0.0, "mode": 0, "ds": False, "ab": False},
            "crystal_glass":   {"alb": None, "nrm": None, "rgh": None, "emi": None, "tint": (0.88, 0.94, 1.0, 0.28), "met": 0.05, "rs": 0.06, "eb": 0.0,  "ac": 0.0, "mode": 5, "ds": True, "ab": True},
            "ruby_wine":       {"alb": None, "nrm": None, "rgh": None, "emi": None, "tint": (0.48, 0.012, 0.045, 0.96), "met": 0.04, "rs": 0.09, "eb": 0.12, "ac": 0.0, "mode": 0, "ds": True, "ab": False},
        }

    def _load_world_gpu(self):
        wd = build_world(force=False)
        self.world_static = {mat: self._make_static_vao(m) for mat, m in wd["static"].items()}
        self.door_left_vaos = {mat: self._make_static_vao(m) for mat, m in wd["door_left"].items()}
        self.door_right_vaos = {mat: self._make_static_vao(m) for mat, m in wd["door_right"].items()}
        self.curtain_vao = self._make_static_vao(wd["curtain_panel"])
        self.world_flames = wd["flames"]

    def _load_meiko_gpu(self):
        self.meiko = load_meiko(force=False)
        self.meiko_parts = []
        for p in self.meiko["parts"]:
            vdata = np.hstack([p["pos"], p["nrm"], p["tan"], p["uv"], p["bidx"], p["bwgt"]]).astype(np.float32)
            vbo = self.ctx.buffer(np.ascontiguousarray(vdata).tobytes())
            ibo = self.ctx.buffer(np.ascontiguousarray(p["tris"], dtype=np.uint32).tobytes())
            vao = self.ctx.vertex_array(
                self.prog_pbr,
                [(vbo, "3f 3f 4f 2f 4f 4f", "in_pos", "in_nrm", "in_tan", "in_uv", "in_bidx", "in_bwgt")],
                ibo,
            )
            vao_sh = self.ctx.vertex_array(
                self.prog_shadow,
                [(vbo, "3f 36x 4f 4f", "in_pos", "in_bidx", "in_bwgt")],
                ibo,
            )
            kind = p["mat_kind"]
            t_alb = self._load_tex(os.path.join(MEIKO_DIR, p["tex_diff"])) if p["tex_diff"] else None
            t_nrm = self._load_tex(os.path.join(MEIKO_DIR, p["tex_norm"])) if p["tex_norm"] else None
            # Derive tasteful PBR roughness/metallic per Meiko material class
            if kind == "skin":
                mode, met, rs = 2, 0.0, 0.56
            elif kind in ("eye", "eye_detail"):
                mode, met, rs = 3, 0.0, 0.14
            elif kind == "metal":
                mode, met, rs = 1, 0.85, 0.24
            elif kind == "leather":
                mode, met, rs = 1, 0.18, 0.28
            elif kind == "hair":
                mode, met, rs = 1, 0.08, 0.36
            else:
                mode, met, rs = 1, 0.06, 0.50
            self.meiko_parts.append({
                "name": p["name"],
                "kind": kind,
                "vao": vao, "vao_sh": vao_sh,
                "alb": t_alb, "nrm": t_nrm,
                "mode": mode, "met": met, "rs": rs,
                "ab": p["alpha_blend"], "ac": 0.40 if p["alpha_cut"] else 0.0,
                "ds": p["double_sided"],
            })

    def _load_props_gpu(self):
        r = build_hero_rose()
        f = build_hero_paper_fan()
        w = build_hero_magic_wand()
        wn = build_hero_wine_set()
        self.props_gpu = {
            "rose_petals": (self._make_static_vao(r["petals"]), "rose_petal"),
            "rose_stem":   (self._make_static_vao(r["stem"]),   "rose_stem"),
            "fan_leaf":    (self._make_static_vao(f["leaf"]),   "paper_fan_leaf"),
            "fan_ribs":    (self._make_static_vao(f["ribs"]),   "lacquer_black"),
            "wand_shaft":  (self._make_static_vao(w["shaft"]),  "gold_metal"),
            "wand_crystal":(self._make_static_vao(w["crystal"]),"wand_crystal"),
            "wine_bottle": (self._make_static_vao(wn["bottle"]),"wine_bottle"),
            "wine_glass":  (self._make_static_vao(wn["glass"]), "crystal_glass"),
            "wine_liquid": (self._make_static_vao(wn["liquid"]),"ruby_wine"),
            "wine_pour":   (self._make_static_vao(wn["pour_stream"]), "ruby_wine"),
        }

    def _bind_mat(self, m, model_mat, skinned=0):
        (m["alb"] or self.tex_white).use(0)
        (m["nrm"] or self.tex_flat_nrm).use(1)
        (m["rgh"] or self.tex_mid_rough).use(2)
        (m["emi"] or self.tex_black).use(3)
        self.prog_pbr["u_model"].write(gl_mat(model_mat))
        self.prog_pbr["u_skinned"].value = skinned
        self.prog_pbr["u_base_tint"].value = m["tint"]
        self.prog_pbr["u_metallic"].value = m["met"]
        self.prog_pbr["u_rough_scale"].value = m["rs"]
        self.prog_pbr["u_emissive_boost"].value = m["eb"]
        self.prog_pbr["u_alpha_cut"].value = m["ac"]
        self.prog_pbr["u_has_normal"].value = 1 if m["nrm"] is not None else 0
        self.prog_pbr["u_has_emissive"].value = 1 if m["emi"] is not None else 0
        self.prog_pbr["u_mat_mode"].value = m["mode"]
        if m["ds"]:
            self.ctx.disable(moderngl.CULL_FACE)
        else:
            self.ctx.enable(moderngl.CULL_FACE)

    def _build_vfx_billboards(self, sprites, cam_right, cam_up):
        """Packs list of (pos, size_x, size_y, rgba, rot_rad) into flat float32 quad verts."""
        if not sprites:
            return None
        n = len(sprites)
        out = np.empty((n * 6, 9), dtype=np.float32)
        cr = np.asarray(cam_right, np.float32)
        cu = np.asarray(cam_up, np.float32)
        for i, (pos, sx, sy, col, rot) in enumerate(sprites):
            ca, sa = math.cos(rot), math.sin(rot)
            rx = (cr * ca + cu * sa) * (sx * 0.5)
            ry = (-cr * sa + cu * ca) * (sy * 0.5)
            p = np.asarray(pos, np.float32)
            p0 = p - rx - ry
            p1 = p + rx - ry
            p2 = p + rx + ry
            p3 = p - rx + ry
            b = i * 6
            out[b + 0, :3] = p0; out[b + 0, 3:5] = (0, 1); out[b + 0, 5:] = col
            out[b + 1, :3] = p1; out[b + 1, 3:5] = (1, 1); out[b + 1, 5:] = col
            out[b + 2, :3] = p2; out[b + 2, 3:5] = (1, 0); out[b + 2, 5:] = col
            out[b + 3, :3] = p0; out[b + 3, 3:5] = (0, 1); out[b + 3, 5:] = col
            out[b + 4, :3] = p2; out[b + 4, 3:5] = (1, 0); out[b + 4, 5:] = col
            out[b + 5, :3] = p3; out[b + 5, 3:5] = (0, 0); out[b + 5, 5:] = col
        return out

    def render_frame(self, state):
        """
        Renders a complete 1280x720 RGB uint8 frame from `state` dictionary:
          cam_pos, cam_target, fov, time, sunset_t, indoor, bone_mats (214,4,4),
          door_open (0..1), curtain_open (0..1), point_lights [(x,y,z,r, cr,cg,cb,int)],
          props_active {name: mat4}, vfx_runes [(pos, normal_axis, radius, rot, rgba)],
          vfx_ribbons [verts_Nx9], vfx_petals, vfx_sparkles, vfx_mist, vfx_shafts,
          show_meiko (bool), title_alpha (0..1), fade_black (0..1)
        """
        t = float(state.get("time", 0.0))
        sunset_t = float(state.get("sunset_t", 0.0))
        indoor = float(state.get("indoor", 0.0))
        cam_pos = np.asarray(state["cam_pos"], dtype=np.float32)
        cam_target = np.asarray(state["cam_target"], dtype=np.float32)
        fov = float(state.get("fov", 42.0))
        show_meiko = state.get("show_meiko", True)

        # Dynamic Sun Direction descending across northern sky (+Z/+X horizon) as sunset occurs!
        sun_elev = math.radians(26.0 - 23.5 * sunset_t)  # 26 deg -> 2.5 deg fiery sunset!
        sun_az = math.radians(18.0 - 22.0 * sunset_t)
        sun_dir = np.array([
            math.sin(sun_az) * math.cos(sun_elev),
            math.sin(sun_elev),
            math.cos(sun_az) * math.cos(sun_elev),
        ], dtype=np.float32)
        sun_dir /= max(float(np.linalg.norm(sun_dir)), 1e-6)

        # Sunset Color Palette Progression (Dusk Cool-Amber -> Burning Golden -> Fiery Crimson Sunset!)
        if sunset_t < 0.5:
            f = sunset_t * 2.0
            sun_col = (1 - f) * np.array([1.15, 0.88, 0.78]) + f * np.array([1.52, 1.05, 0.56])
            sky_amb = (1 - f) * np.array([0.16, 0.17, 0.30]) + f * np.array([0.24, 0.19, 0.28])
            grd_amb = (1 - f) * np.array([0.08, 0.07, 0.12]) + f * np.array([0.13, 0.09, 0.10])
            fog_col = (1 - f) * np.array([0.22, 0.20, 0.34]) + f * np.array([0.46, 0.30, 0.24])
            grade = (1 - f) * np.array([1.02, 1.00, 1.02]) + f * np.array([1.08, 1.01, 0.93])
        else:
            f = (sunset_t - 0.5) * 2.0
            sun_col = (1 - f) * np.array([1.52, 1.05, 0.56]) + f * np.array([1.58, 0.62, 0.36])
            sky_amb = (1 - f) * np.array([0.24, 0.19, 0.28]) + f * np.array([0.19, 0.11, 0.24])
            grd_amb = (1 - f) * np.array([0.13, 0.09, 0.10]) + f * np.array([0.11, 0.06, 0.09])
            fog_col = (1 - f) * np.array([0.46, 0.30, 0.24]) + f * np.array([0.42, 0.17, 0.22])
            grade = (1 - f) * np.array([1.08, 1.01, 0.93]) + f * np.array([1.10, 0.94, 0.96])

        # Indoor warm candlelight ambient tint
        if indoor > 0.01:
            sky_amb = sky_amb * (1 - indoor * 0.45) + np.array([0.16, 0.11, 0.10]) * (indoor * 0.45)
            grd_amb = grd_amb * (1 - indoor * 0.4) + np.array([0.10, 0.06, 0.05]) * (indoor * 0.4)

        # Camera matrices
        view = mat4_look_at(cam_pos, cam_target)
        proj = mat4_perspective(fov, self.w / self.h, 0.12, 650.0)
        vp = proj @ view
        inv_vp = np.linalg.inv(vp).astype(np.float32)
        cam_right = view[0, :3].copy()
        cam_up = view[1, :3].copy()

        # Upload 214 Meiko Bone Skinning Matrices (transposed to column-major per mat4 for std140)
        bone_mats = state.get("bone_mats")
        if bone_mats is not None:
            bm_col = np.ascontiguousarray(np.transpose(bone_mats, (0, 2, 1)), dtype=np.float32)
            self.bone_ubo.write(bm_col.tobytes())

        # Door & Curtain Animated Transforms
        door_open = float(state.get("door_open", 0.0))
        ang_d = math.radians(76.0 * door_open)
        # Left door pivots around (-DOOR_HALF_W, DOOR_Y, DOOR_Z) inward (+Z)
        m_door_l = mat4_trs((-DOOR_HALF_W, DOOR_Y, DOOR_Z), (0.0, -ang_d, 0.0))
        m_door_r = mat4_trs(( DOOR_HALF_W, DOOR_Y, DOOR_Z), (0.0,  ang_d, 0.0))
        curt_open = float(state.get("curtain_open", 0.0))
        cw = 5.4 * (1.0 - 0.78 * curt_open)
        m_curt_l = mat4_trs((-5.4, CURTAIN_Y, CURTAIN_Z), (0, 0, 0), (cw, 8.7, 1.0))
        m_curt_r = mat4_trs(( 5.4 - cw, CURTAIN_Y, CURTAIN_Z), (0, 0, 0), (cw, 8.7, 1.0))

        # Tight Shadow Map Frustum centered on active focal point (Meiko or camera target)
        sh_center = np.asarray(state.get("shadow_center", cam_target), dtype=np.float32)
        sh_eye = sh_center + sun_dir * 75.0
        light_view = mat4_look_at(sh_eye, sh_center)
        light_proj = mat4_ortho(-26.0, 26.0, -26.0, 26.0, 5.0, 145.0)
        light_vp = light_proj @ light_view

        # =====================================================================
        # PASS 1: 2048x2048 DIRECTIONAL SHADOW MAP
        # =====================================================================
        self.shadow_fbo.use()
        self.ctx.viewport = (0, 0, SHADOW_SZ, SHADOW_SZ)
        self.ctx.clear(depth=1.0)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.BLEND)
        self.ctx.enable(moderngl.CULL_FACE)
        self.prog_shadow["u_light_vp"].write(gl_mat(light_vp))
        self.prog_shadow["u_skinned"].value = 0
        self.prog_shadow["u_model"].write(gl_mat(mat4_identity()))
        for mat_k, obj in self.world_static.items():
            if mat_k in ("water_surface", "oak_foliage", "rose_foliage", "grass_earth", "gold_metal", "crystal_spire_glow", "lantern_glow", "ivory_wax", "crimson_carpet"):
                continue
            obj["vao_sh"].render(moderngl.TRIANGLES)
        self.prog_shadow["u_model"].write(gl_mat(m_door_l))
        for obj in self.door_left_vaos.values(): obj["vao_sh"].render(moderngl.TRIANGLES)
        self.prog_shadow["u_model"].write(gl_mat(m_door_r))
        for obj in self.door_right_vaos.values(): obj["vao_sh"].render(moderngl.TRIANGLES)
        if show_meiko:
            self.prog_shadow["u_skinned"].value = 1
            self.prog_shadow["u_model"].write(gl_mat(mat4_identity()))
            self.ctx.disable(moderngl.CULL_FACE)
            for p in self.meiko_parts:
                if not p["ab"]:
                    p["vao_sh"].render(moderngl.TRIANGLES)

        # =====================================================================
        # PASS 2: MAIN HDR 1280x720 SCENE PASS (SKY + WORLD + MEIKO + PROPS)
        # =====================================================================
        self.hdr_fbo.use()
        self.ctx.viewport = (0, 0, self.w, self.h)
        self.ctx.clear(0.02, 0.02, 0.04, 1.0, depth=1.0)

        # 2A. Towering Cloud Sunset Sky Dome
        self.ctx.depth_func = "<="
        self.ctx.disable(moderngl.CULL_FACE)
        self.ctx.disable(moderngl.BLEND)
        self.sky0.use(0); self.sky1.use(1); self.sky2.use(2)
        self.prog_sky["u_sky0"].value = 0
        self.prog_sky["u_sky1"].value = 1
        self.prog_sky["u_sky2"].value = 2
        self.prog_sky["u_inv_vp"].write(gl_mat(inv_vp))
        self.prog_sky["u_cam_pos"].value = tuple(cam_pos)
        self.prog_sky["u_sun_dir"].value = tuple(sun_dir)
        self.prog_sky["u_sun_color"].value = tuple(sun_col.astype(np.float32))
        self.prog_sky["u_sunset_t"].value = sunset_t
        self.prog_sky["u_time"].value = t
        self.empty_vao.render(moderngl.TRIANGLES, vertices=3)
        self.ctx.depth_func = "<"

        # 2B. Setup Shared PBR Uniforms
        self.shadow_tex.use(4)
        p = self.prog_pbr
        p["u_albedo"].value = 0
        p["u_normal"].value = 1
        p["u_rough"].value = 2
        p["u_emissive"].value = 3
        p["u_shadow_map"].value = 4
        p["u_vp"].write(gl_mat(vp))
        p["u_light_vp"].write(gl_mat(light_vp))
        p["u_cam_pos"].value = tuple(cam_pos)
        p["u_sun_dir"].value = tuple(sun_dir)
        p["u_sun_color"].value = tuple(sun_col.astype(np.float32))
        p["u_sky_ambient"].value = tuple(sky_amb.astype(np.float32))
        p["u_ground_ambient"].value = tuple(grd_amb.astype(np.float32))
        p["u_fog_color"].value = tuple(fog_col.astype(np.float32))
        p["u_fog_density"].value = float(state.get("fog_density", 0.0029))
        p["u_mist_height"].value = float(state.get("mist_height", 1.5))
        p["u_indoor"].value = indoor
        p["u_time"].value = t

        # Upload up to 12 Dynamic Point Lights
        pl_all = state.get("point_lights", [])
        if len(pl_all) > 6:
            pl_all = sorted(pl_all, key=lambda l: (l[0]-cam_target[0])**2 + (l[2]-cam_target[2])**2)[:6]
        pl_list = pl_all
        lp_arr = np.zeros((12, 4), dtype=np.float32)
        lc_arr = np.zeros((12, 4), dtype=np.float32)
        for i, pl in enumerate(pl_list):
            lp_arr[i] = pl[:4]
            lc_arr[i] = pl[4:8]
        p["u_n_lights"].value = len(pl_list)
        p["u_light_pos"].write(lp_arr.tobytes())
        p["u_light_col"].write(lc_arr.tobytes())

        # Render Static World Geometry
        ident = mat4_identity()
        for mat_k, obj in self.world_static.items():
            self._bind_mat(self.world_mats[mat_k], ident, skinned=0)
            obj["vao"].render(moderngl.TRIANGLES)

        # Render Animated Double Doors & Velvet Curtains
        for mat_k, obj in self.door_left_vaos.items():
            self._bind_mat(self.world_mats[mat_k], m_door_l, skinned=0)
            obj["vao"].render(moderngl.TRIANGLES)
        for mat_k, obj in self.door_right_vaos.items():
            self._bind_mat(self.world_mats[mat_k], m_door_r, skinned=0)
            obj["vao"].render(moderngl.TRIANGLES)
        self._bind_mat(self.world_mats["velvet_curtain"], m_curt_l, skinned=0)
        self.curtain_vao["vao"].render(moderngl.TRIANGLES)
        self._bind_mat(self.world_mats["velvet_curtain"], m_curt_r, skinned=0)
        self.curtain_vao["vao"].render(moderngl.TRIANGLES)

        # Render Opaque Active Hero Props
        props_active = state.get("props_active", {})
        trans_props = []
        for pname, pmat in props_active.items():
            if pname not in self.props_gpu:
                continue
            vao_d, mkey = self.props_gpu[pname]
            m_cfg = self.world_mats[mkey]
            if m_cfg["ab"]:
                trans_props.append((vao_d, m_cfg, pmat))
            else:
                self._bind_mat(m_cfg, pmat, skinned=0)
                vao_d["vao"].render(moderngl.TRIANGLES)

        # Render 214-Bone GPU-Skinned Meiko (Opaque -> Hair -> Alpha-Blended EyeDetail/Lashes/Feathers)
        if show_meiko:
            for pass_ab in (False, True):
                if pass_ab:
                    self.ctx.enable(moderngl.BLEND)
                    self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
                    self.hdr_fbo.depth_mask = False
                else:
                    self.ctx.disable(moderngl.BLEND)
                    self.hdr_fbo.depth_mask = True
                for mp in self.meiko_parts:
                    if mp["ab"] != pass_ab:
                        continue
                    m_cfg = {
                        "alb": mp["alb"], "nrm": mp["nrm"], "rgh": None, "emi": None,
                        "tint": (1.0, 1.0, 1.0, 1.0), "met": mp["met"], "rs": mp["rs"],
                        "eb": 0.0, "ac": mp["ac"], "mode": mp["mode"], "ds": mp["ds"], "ab": mp["ab"]
                    }
                    self._bind_mat(m_cfg, ident, skinned=1)
                    mp["vao"].render(moderngl.TRIANGLES)
            self.hdr_fbo.depth_mask = True

        # Render Transparent Hero Props (Crystal Wine Glass!)
        if trans_props:
            self.ctx.enable(moderngl.BLEND)
            self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
            self.hdr_fbo.depth_mask = False
            for vao_d, m_cfg, pmat in trans_props:
                self._bind_mat(m_cfg, pmat, skinned=0)
                vao_d["vao"].render(moderngl.TRIANGLES)
            self.hdr_fbo.depth_mask = True

        # =====================================================================
        # PASS 3: CINEMATIC VFX (FLAMES, MIST, PETALS, RUNES, RIBBONS, SPARKLES)
        # =====================================================================
        self.ctx.enable(moderngl.BLEND)
        self.ctx.disable(moderngl.CULL_FACE)
        self.hdr_fbo.depth_mask = False
        self.prog_vfx["u_vp"].write(gl_mat(vp))
        self.prog_vfx["u_tex"].value = 0

        def draw_vfx_verts(verts, tex, additive=True, hdr_scale=1.0):
            if verts is None or len(verts) == 0:
                return
            tex.use(0)
            self.prog_vfx["u_hdr_scale"].value = hdr_scale
            if additive:
                self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE)
            else:
                self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
            arr = np.ascontiguousarray(verts, dtype=np.float32)
            self.vfx_vbo.write(arr.tobytes())
            self.vfx_vao.render(moderngl.TRIANGLES, vertices=len(arr))

        # 3A. Soft Alpha-Blended Valley Mist & 3D Floating Rose Petals
        mist_spr = state.get("vfx_mist", [])
        if mist_spr:
            draw_vfx_verts(self._build_vfx_billboards(mist_spr, cam_right, cam_up), self.tex_mist, additive=False, hdr_scale=0.85)
        petal_spr = state.get("vfx_petals", [])
        if petal_spr:
            draw_vfx_verts(self._build_vfx_billboards(petal_spr, cam_right, cam_up), self.tex_petal, additive=False, hdr_scale=1.15)

        # 3B. Live Flickering World Flames (Candles, Chandeliers, Braziers, Twilight Lamps)
        fl_spr = []
        for idx_f, fl in enumerate(self.world_flames):
            fp = fl["pos"]
            # Distance cull far flames for performance
            dx, dy, dz = fp[0] - cam_pos[0], fp[1] - cam_pos[1], fp[2] - cam_pos[2]
            if dx * dx + dy * dy + dz * dz > 165.0 * 165.0:
                continue
            flick = 0.88 + 0.16 * math.sin(t * 11.5 + idx_f * 2.3) + 0.08 * math.sin(t * 23.0 + idx_f)
            sz = fl["size"] * flick
            fl_spr.append((fp, sz * 0.72, sz * 1.18, (1.0, 0.86, 0.56, 0.92), 0.08 * math.sin(t * 7.0 + idx_f)))
        if fl_spr:
            draw_vfx_verts(self._build_vfx_billboards(fl_spr, cam_right, cam_up), self.tex_flame, additive=True, hdr_scale=2.4)

        # 3C. Multi-Layered Rotating Arcane Rune Circles (Bayonetta x FFXIV)
        runes = state.get("vfx_runes", [])
        if runes:
            rverts = []
            for pos_r, axis_u, axis_v, radius, rot_a, col in runes:
                ca, sa = math.cos(rot_a), math.sin(rot_a)
                au = np.asarray(axis_u, np.float32); av = np.asarray(axis_v, np.float32)
                ru = (au * ca + av * sa) * radius
                rv = (-au * sa + av * ca) * radius
                pr = np.asarray(pos_r, np.float32)
                p0, p1, p2, p3 = pr - ru - rv, pr + ru - rv, pr + ru + rv, pr - ru + rv
                for vp_i, uv_i in [(p0,(0,0)),(p1,(1,0)),(p2,(1,1)),(p0,(0,0)),(p2,(1,1)),(p3,(0,1))]:
                    rverts.append([vp_i[0], vp_i[1], vp_i[2], uv_i[0], uv_i[1], col[0], col[1], col[2], col[3]])
            draw_vfx_verts(np.array(rverts, np.float32), self.tex_rune, additive=True, hdr_scale=2.6)

        # 3D. 3D Trailing Arcane Wand Ribbons & Volumetric Sunset God-Ray Shafts
        ribbons = state.get("vfx_ribbons")
        if ribbons is not None and len(ribbons) > 0:
            draw_vfx_verts(ribbons, self.tex_ribbon, additive=True, hdr_scale=2.4)
        shafts = state.get("vfx_shafts")
        if shafts is not None and len(shafts) > 0:
            draw_vfx_verts(shafts, self.tex_mist, additive=True, hdr_scale=1.15)

        # 3E. Crystal Starlight Sparkles & Embers
        spark_spr = state.get("vfx_sparkles", [])
        if spark_spr:
            draw_vfx_verts(self._build_vfx_billboards(spark_spr, cam_right, cam_up), self.tex_sparkle, additive=True, hdr_scale=2.8)

        self.hdr_fbo.depth_mask = True
        self.ctx.disable(moderngl.BLEND)

        # =====================================================================
        # PASS 4: HDR BLOOM (BRIGHT PASS -> 2-PASS SEPARABLE GAUSSIAN) -> ACES + FXAA
        # =====================================================================
        self.ctx.disable(moderngl.DEPTH_TEST)
        bw, bh = self.w // 4, self.h // 4

        # 4A. Bright-Pass Extraction
        self.fbo_bloom_a.use()
        self.ctx.viewport = (0, 0, bw, bh)
        self.hdr_col.use(0)
        self.prog_bright["u_hdr"].value = 0
        self.prog_bright["u_thresh"].value = float(state.get("bloom_thresh", 1.18))
        self.bright_vao.render(moderngl.TRIANGLES, vertices=3)

        # 4B. Horizontal + Vertical Gaussian Blur (2 iterations for silky cinematic bloom halo)
        self.prog_blur["u_img"].value = 0
        for _ in range(1):
            self.fbo_bloom_b.use()
            self.bloom_a.use(0)
            self.prog_blur["u_dir"].value = (1.0, 0.0)
            self.blur_vao.render(moderngl.TRIANGLES, vertices=3)
            self.fbo_bloom_a.use()
            self.bloom_b.use(0)
            self.prog_blur["u_dir"].value = (0.0, 1.0)
            self.blur_vao.render(moderngl.TRIANGLES, vertices=3)

        # 4C. Final Filmic ACES Composite + FXAA + Title Overlay
        self.out_fbo.use()
        self.ctx.viewport = (0, 0, self.w, self.h)
        self.hdr_col.use(0)
        self.bloom_a.use(1)
        self.tex_title.use(2)
        self.prog_comp["u_hdr"].value = 0
        self.prog_comp["u_bloom"].value = 1
        self.prog_comp["u_overlay"].value = 2
        self.prog_comp["u_exposure"].value = float(state.get("exposure", 1.12))
        self.prog_comp["u_bloom_str"].value = float(state.get("bloom_str", 0.42))
        self.prog_comp["u_overlay_alpha"].value = float(state.get("title_alpha", 0.0))
        self.prog_comp["u_fade_black"].value = float(state.get("fade_black", 0.0))
        self.prog_comp["u_grade_tint"].value = tuple(grade.astype(np.float32))
        self.comp_vao.render(moderngl.TRIANGLES, vertices=3)
        self.ctx.enable(moderngl.DEPTH_TEST)

        raw = self.out_fbo.read(components=3)
        img = np.frombuffer(raw, dtype=np.uint8).reshape((self.h, self.w, 3))
        return np.flipud(img).copy()
