"""
Production OpenGL 4.5 HDR PBR Cinematic Renderer for "Ethereal Day"
(Ultimate Idol: Mega Star Pro — MBSE).

Features:
- 2048x2048 PCF Soft Directional Sun Shadow Map (static world + dynamically skinned MEIKO)
- 4x MSAA RGBA16F HDR Framebuffer
- Painterly 2048x1024 Panoramic Sky Dome + Aerial Perspective Atmospheric Scattering
- Calibrated Project DIVA Future Tone Character PBR Shader (skin SSS, rich chestnut Kajiya-Kay
  hair highlight, deep royal-sapphire crystal leather, sparkling sapphire iris, blush control)
- World PBR Shader (normal/spec/emissive maps, animated water ripples, backlit wind-flutter
  3D-bent sakura/emerald foliage cards, glossy marble/glass Fresnel reflections)
- Dynamic 3D VFX: tumbling sakura petals, luminous cyan/gold stardust, animated city maglev
  sky-trains, rotating glowing PSO2 beat rings
- Multi-pass HDR Gaussian Bloom + Filmic ACES Tone Mapping + Cinematic Color Grading
- Smooth fade & crystalline "Ethereal Day" title overlay support
"""
import os
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import moderngl

from xps_loader import load_xps_model, compute_bone_matrices
from world_builder import build_stage_and_city


def look_at(eye, target, up=(0.0, 1.0, 0.0)):
    eye = np.asarray(eye, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    up = np.asarray(up, dtype=np.float32)
    f = target - eye
    fl = float(np.linalg.norm(f))
    f = f / max(fl, 1e-6)
    r = np.cross(f, up)
    rl = float(np.linalg.norm(r))
    if rl < 1e-5:
        r = np.cross(f, np.array([1.0, 0.0, 0.0], dtype=np.float32))
        rl = max(float(np.linalg.norm(r)), 1e-6)
    r /= rl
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


def ortho(left, right, bottom, top, near, far):
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = 2.0 / (right - left)
    m[1, 1] = 2.0 / (top - bottom)
    m[2, 2] = -2.0 / (far - near)
    m[0, 3] = -(right + left) / (right - left)
    m[1, 3] = -(top + bottom) / (top - bottom)
    m[2, 3] = -(far + near) / (far - near)
    return m


# =============================================================================
# GLSL SHADERS
# =============================================================================

SHADOW_STATIC_VS = """#version 330 core
layout(location = 0) in vec3 in_pos;
layout(location = 3) in vec2 in_uv;
uniform mat4 u_light_vp;
uniform mat4 u_model;
out vec2 v_uv;
void main() {
    v_uv = in_uv;
    gl_Position = u_light_vp * u_model * vec4(in_pos, 1.0);
}
"""

SHADOW_SKIN_VS = """#version 330 core
layout(location = 0) in vec3 in_pos;
layout(location = 3) in vec2 in_uv;
layout(location = 4) in ivec4 in_bidx;
layout(location = 5) in vec4 in_bwgt;
uniform mat4 u_bones[214];
uniform mat4 u_light_vp;
out vec2 v_uv;
void main() {
    mat4 skin = u_bones[in_bidx.x] * in_bwgt.x + u_bones[in_bidx.y] * in_bwgt.y +
                u_bones[in_bidx.z] * in_bwgt.z + u_bones[in_bidx.w] * in_bwgt.w;
    v_uv = in_uv;
    gl_Position = u_light_vp * skin * vec4(in_pos, 1.0);
}
"""

SHADOW_FS = """#version 330 core
in vec2 v_uv;
uniform sampler2D u_diffuse;
uniform float u_alpha_cutout;
void main() {
    if (u_alpha_cutout > 0.0) {
        if (texture(u_diffuse, v_uv).a < u_alpha_cutout) discard;
    }
}
"""

SKY_VS = """#version 330 core
layout(location = 0) in vec2 in_p;
out vec2 v_ndc;
void main() {
    v_ndc = in_p;
    gl_Position = vec4(in_p, 0.9999, 1.0);
}
"""

SKY_FS = """#version 330 core
in vec2 v_ndc;
uniform mat4 u_inv_vp;
uniform vec3 u_cam_pos;
uniform sampler2D u_sky_tex;
uniform float u_time;
out vec4 fragColor;

const float PI = 3.14159265359;

void main() {
    vec4 wp = u_inv_vp * vec4(v_ndc, 1.0, 1.0);
    vec3 dir = normalize(wp.xyz / wp.w - u_cam_pos);
    float az = atan(dir.x, dir.z);
    if (az < 0.0) az += 2.0 * PI;
    float u = fract(az / (2.0 * PI) + u_time * 0.00035);
    float v = 0.5 - asin(clamp(dir.y, -1.0, 1.0)) / PI;
    vec3 col = pow(texture(u_sky_tex, vec2(u, v)).rgb, vec3(2.2));
    // Boost sun corona into HDR range for silky Bloom glow
    vec3 sun_d = normalize(vec3(0.74, 0.54, 0.40));
    float sdot = max(dot(dir, sun_d), 0.0);
    col += vec3(1.5, 1.35, 1.15) * pow(sdot, 180.0) * 1.4;
    col += vec3(0.65, 0.55, 0.62) * pow(sdot, 14.0) * 0.25;
    fragColor = vec4(col, 1.0);
}
"""

WORLD_VS = """#version 330 core
layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_nrm;
layout(location = 2) in vec4 in_tan;
layout(location = 3) in vec2 in_uv;

uniform mat4 u_model;
uniform mat4 u_view;
uniform mat4 u_proj;
uniform mat4 u_light_vp;
uniform float u_time;
uniform int u_wind_flutter;

out vec3 v_world_pos;
out vec3 v_world_nrm;
out vec3 v_world_tan;
out vec3 v_world_bitan;
out vec2 v_uv;
out vec4 v_light_pos;

void main() {
    vec3 p = in_pos;
    if (u_wind_flutter == 1) {
        // Gentle breeze swaying 3D volumetric sakura & emerald foliage cards
        float phase = u_time * 2.1 + p.x * 0.65 + p.z * 0.55 + p.y * 0.4;
        float sway = sin(phase) * 0.065 + sin(phase * 1.9 + 1.1) * 0.025;
        p.x += sway;
        p.z += cos(phase * 0.85) * 0.045;
        p.y += sin(phase * 1.3) * 0.02;
    }
    vec4 wp = u_model * vec4(p, 1.0);
    mat3 nmat = mat3(u_model);
    vec3 N = normalize(nmat * in_nrm);
    vec3 T = normalize(nmat * in_tan.xyz);
    T = normalize(T - dot(T, N) * N);
    vec3 B = cross(N, T) * in_tan.w;

    v_world_pos = wp.xyz;
    v_world_nrm = N;
    v_world_tan = T;
    v_world_bitan = B;
    v_uv = in_uv;
    v_light_pos = u_light_vp * wp;
    gl_Position = u_proj * u_view * wp;
}
"""

WORLD_FS = """#version 330 core
in vec3 v_world_pos;
in vec3 v_world_nrm;
in vec3 v_world_tan;
in vec3 v_world_bitan;
in vec2 v_uv;
in vec4 v_light_pos;

uniform sampler2D u_diffuse;
uniform sampler2D u_normal;
uniform sampler2D u_spec;
uniform sampler2D u_emissive;
uniform sampler2D u_shadow_map;

uniform int u_has_normal;
uniform int u_has_spec;
uniform int u_has_emissive;
uniform int u_mat_mode; // 0=standard_arch, 1=foliage, 2=water, 3=emissive_glow, 4=glass_rail, 5=palace_roof
uniform vec3 u_tint;
uniform vec3 u_emissive_col;
uniform float u_emissive_boost;
uniform float u_roughness;
uniform float u_reflectivity;
uniform float u_alpha_cutout;
uniform float u_opacity;

uniform vec3 u_cam_pos;
uniform vec3 u_sun_dir;
uniform vec3 u_sun_color;
uniform float u_time;

out vec4 fragColor;

vec3 srgb_to_lin(vec3 c) { return pow(max(c, vec3(0.0)), vec3(2.2)); }

float calc_shadow(vec4 lp, vec3 N, vec3 L) {
    vec3 proj = lp.xyz / lp.w * 0.5 + 0.5;
    if (proj.x < 0.01 || proj.x > 0.99 || proj.y < 0.01 || proj.y > 0.99 || proj.z > 0.999)
        return 1.0;
    float bias = max(0.0012 * (1.0 - dot(N, L)), 0.00045);
    float shadow = 0.0;
    vec2 texel = 1.0 / vec2(textureSize(u_shadow_map, 0));
    for (int x = -1; x <= 1; ++x) {
        for (int y = -1; y <= 1; ++y) {
            float d = texture(u_shadow_map, proj.xy + vec2(x, y) * texel * 1.4).r;
            shadow += (proj.z - bias > d) ? 0.0 : 1.0;
        }
    }
    return shadow / 9.0;
}

vec3 sample_sky_env(vec3 R) {
    float h = clamp(R.y, -0.3, 1.0);
    vec3 horiz = vec3(0.76, 0.88, 1.00);
    vec3 zen = vec3(0.14, 0.44, 0.92);
    vec3 rose = vec3(1.00, 0.72, 0.88);
    vec3 c = mix(horiz, zen, pow(max(h, 0.0), 0.65));
    // Subtle pink castle reflection tint toward +Z
    float pz = pow(max(R.z, 0.0), 3.0) * (1.0 - abs(h));
    c = mix(c, rose, pz * 0.48);
    // Crisp specular sun reflection sparkle
    vec3 L = normalize(u_sun_dir);
    c += vec3(2.2, 2.0, 1.8) * pow(max(dot(R, L), 0.0), 96.0);
    return c;
}

vec3 apply_aerial_perspective(vec3 col, vec3 wp) {
    float dist = length(wp - u_cam_pos);
    // Serene luminous cyan-rose Makoto Shinkai / FF14 daylight distance haze
    float fog = 1.0 - exp(-max(dist - 55.0, 0.0) * 0.00145);
    fog = clamp(fog, 0.0, 0.30);
    vec3 vdir = normalize(wp - u_cam_pos);
    float palace_dir = pow(max(vdir.z, 0.0), 2.0);
    vec3 haze_col = mix(vec3(0.42, 0.74, 1.00), vec3(0.92, 0.68, 0.88), palace_dir * 0.42);
    return mix(col, haze_col, fog);
}

void main() {
    vec4 ds = texture(u_diffuse, v_uv);
    float alpha = ds.a * u_opacity;
    if (u_alpha_cutout > 0.0 && alpha < u_alpha_cutout) discard;

    vec3 N = normalize(v_world_nrm);
    if (!gl_FrontFacing) N = -N;
    vec3 T = normalize(v_world_tan);
    vec3 B = normalize(v_world_bitan);

    if (u_has_normal == 1 && u_mat_mode != 2 && u_mat_mode != 3) {
        vec3 nm = texture(u_normal, v_uv).xyz * 2.0 - 1.0;
        nm.xy *= 0.85;
        N = normalize(T * nm.x + B * nm.y + N * max(nm.z, 0.15));
    }

    vec3 V = normalize(u_cam_pos - v_world_pos);
    vec3 L = normalize(u_sun_dir);
    vec3 H = normalize(L + V);
    float NdotV = max(dot(N, V), 0.001);
    float fres = pow(1.0 - NdotV, 3.8);

    // Pure glowing photonic rings / neon accent strips (feeds HDR Bloom!)
    if (u_mat_mode == 3) {
        vec3 core = u_emissive_col * u_emissive_boost * (0.85 + 0.45 * fres);
        core = apply_aerial_perspective(core, v_world_pos);
        fragColor = vec4(core, 1.0);
        return;
    }

    // Animated serene aqua reflecting water pools & sky-ocean
    if (u_mat_mode == 2) {
        vec2 p = v_world_pos.xz;
        float w1 = sin(p.x * 1.8 + u_time * 1.9 + sin(p.y * 1.1) * 0.7);
        float w2 = cos(p.y * 2.3 - u_time * 1.6 + cos(p.x * 0.9) * 0.6);
        float w3 = sin((p.x + p.y) * 3.1 + u_time * 2.5);
        vec3 wn = normalize(vec3((w1 + w3 * 0.5) * 0.045, 1.0, (w2 - w3 * 0.5) * 0.045));
        vec3 R = reflect(-V, wn);
        vec3 refl = sample_sky_env(R);
        vec3 deep = vec3(0.06, 0.34, 0.58);
        float wf = pow(1.0 - max(dot(wn, V), 0.001), 3.0);
        vec3 col = mix(deep, refl, 0.35 + 0.62 * wf);
        float glint = pow(max(dot(wn, H), 0.0), 220.0) * 2.4;
        col += vec3(1.0, 0.95, 0.92) * glint;
        col = apply_aerial_perspective(col, v_world_pos);
        fragColor = vec4(col, 0.92);
        return;
    }

    // Translucent cyan glass safety balustrades
    if (u_mat_mode == 4) {
        vec3 R = reflect(-V, N);
        vec3 refl = sample_sky_env(R);
        float spec = pow(max(dot(N, H), 0.0), 128.0) * 1.6;
        vec3 col = mix(vec3(0.22, 0.72, 0.98), refl, 0.55 + 0.4 * fres) + vec3(1.0) * spec;
        col = apply_aerial_perspective(col, v_world_pos);
        fragColor = vec4(col, clamp(0.24 + 0.55 * fres, 0.22, 0.85));
        return;
    }

    vec3 albedo = srgb_to_lin(ds.rgb) * u_tint;
    float sh = calc_shadow(v_light_pos, N, L);

    // 3D volumetric sakura & emerald foliage cards with backlit sunlight SSS transmission!
    if (u_mat_mode == 1) {
        float NdotL = dot(N, L);
        float wrap = clamp((NdotL + 0.52) / 1.52, 0.0, 1.0);
        // Translucent sunlight glowing through sakura petals / sunlit leaves!
        float back = pow(clamp(dot(V, -L + N * 0.35), 0.0, 1.0), 2.5) * 0.65;
        vec3 sky_amb = mix(vec3(0.32, 0.38, 0.52), vec3(0.55, 0.76, 1.0), N.y * 0.5 + 0.5);
        vec3 col = albedo * (sky_amb * 0.62 + u_sun_color * (wrap * (0.45 + 0.55 * sh) + back * (0.5 + 0.5 * sh)));
        col = apply_aerial_perspective(col, v_world_pos);
        fragColor = vec4(col, 1.0);
        return;
    }

    // Standard & Palace PBR architectural shading
    float NdotL = max(dot(N, L), 0.0);
    float spec_m = (u_has_spec == 1) ? texture(u_spec, v_uv).r : 0.5;
    float shininess = mix(16.0, 140.0, 1.0 - u_roughness);
    float spec = pow(max(dot(N, H), 0.0), shininess) * spec_m * (0.4 + 0.8 * u_reflectivity) * (0.3 + 0.7 * sh);

    vec3 sky_amb = mix(vec3(0.18, 0.28, 0.46), vec3(0.32, 0.58, 0.94), N.y * 0.5 + 0.5);
    // Subtle rose-gold bounce light toward Pink Palace
    float pink_bounce = max(N.z, 0.0) * 0.10;
    sky_amb += vec3(0.95, 0.45, 0.75) * pink_bounce;

    vec3 R = reflect(-V, N);
    vec3 env_refl = sample_sky_env(R) * u_reflectivity * spec_m * (0.06 + 0.65 * fres);

    vec3 col = albedo * (sky_amb * 0.46 + u_sun_color * NdotL * (0.22 + 0.78 * sh)) + u_sun_color * spec * 0.75 + env_refl;

    // Pink crystal palace iridescent rim sparkle
    if (u_mat_mode == 5) {
        col += vec3(1.15, 0.55, 0.88) * fres * 0.45;
    }

    if (u_has_emissive == 1) {
        vec3 em = srgb_to_lin(texture(u_emissive, v_uv).rgb);
        col += em * u_emissive_boost;
    }

    col = apply_aerial_perspective(col, v_world_pos);
    fragColor = vec4(col, alpha);
}
"""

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
uniform mat4 u_light_vp;

out vec3 v_world_pos;
out vec3 v_world_nrm;
out vec3 v_world_tan;
out vec3 v_world_bitan;
out vec2 v_uv;
out vec4 v_light_pos;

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
    v_light_pos = u_light_vp * wp;
    gl_Position = u_proj * u_view * wp;
}
"""

CHAR_FS = """#version 330 core
in vec3 v_world_pos;
in vec3 v_world_nrm;
in vec3 v_world_tan;
in vec3 v_world_bitan;
in vec2 v_uv;
in vec4 v_light_pos;

uniform sampler2D u_diffuse;
uniform sampler2D u_lightmap;
uniform sampler2D u_normal;
uniform sampler2D u_spec;
uniform sampler2D u_refl;
uniform sampler2D u_env;
uniform sampler2D u_shadow_map;

uniform int u_has_lightmap;
uniform int u_has_normal;
uniform int u_has_spec;
uniform int u_has_refl;
uniform int u_has_env;
uniform int u_mat_class; // 0=skin,1=hair,2=eye,3=eye_detail,4=metal,5=gloss_leather,6=fabric,7=face_alpha,8=mouth,9=feathers,10=blush
uniform float u_alpha_cutout;
uniform float u_opacity;

uniform vec3 u_cam_pos;
uniform vec3 u_sun_dir;
uniform vec3 u_sun_color;

out vec4 fragColor;

// Rich Future Tone curve: keeps royal sapphire blue, jet black & dark chestnut hair deep and vivid!
vec3 srgb_to_lin_rich(vec3 c, float gamma_exp) {
    return pow(max(c, vec3(0.0)), vec3(gamma_exp));
}

float calc_char_shadow(vec4 lp, vec3 N, vec3 L) {
    vec3 proj = lp.xyz / lp.w * 0.5 + 0.5;
    if (proj.x < 0.01 || proj.x > 0.99 || proj.y < 0.01 || proj.y > 0.99 || proj.z > 0.999)
        return 1.0;
    float bias = max(0.0022 * (1.0 - dot(N, L)), 0.0008);
    float s = 0.0;
    vec2 texel = 1.0 / vec2(textureSize(u_shadow_map, 0));
    for (int x = -1; x <= 1; ++x)
        for (int y = -1; y <= 1; ++y)
            s += (proj.z - bias > texture(u_shadow_map, proj.xy + vec2(x, y) * texel).r) ? 0.0 : 1.0;
    return s / 9.0;
}

void main() {
    vec4 ds = texture(u_diffuse, v_uv);
    float alpha = ds.a * u_opacity;
    if (u_alpha_cutout > 0.0 && alpha < u_alpha_cutout) discard;

    // Slight chroma-deepening gamma (2.35 on clothes/hair, 2.15 on skin) prevents milky shadows!
    float g_exp = (u_mat_class == 0 || u_mat_class == 2) ? 2.12 : 2.42;
    vec3 albedo = srgb_to_lin_rich(ds.rgb, g_exp);

    if (u_mat_class == 10) {
        fragColor = vec4(albedo * 1.15, alpha);
        return;
    }
    if (u_mat_class == 3) {
        // Eye highlight sparkle: bright HDR catchlight!
        fragColor = vec4(albedo * 1.75, alpha);
        return;
    }

    if (u_has_lightmap == 1) {
        vec3 lm = pow(max(texture(u_lightmap, v_uv).rgb, vec3(0.0)), vec3(2.2));
        albedo *= mix(vec3(1.0), lm, (u_mat_class == 0) ? 0.45 : 0.85);
    }

    vec3 N = normalize(v_world_nrm);
    if (!gl_FrontFacing) N = -N;
    vec3 T = normalize(v_world_tan);
    vec3 B = normalize(v_world_bitan);

    if (u_has_normal == 1 && u_mat_class != 2 && u_mat_class != 7) {
        vec3 nm = texture(u_normal, v_uv).xyz * 2.0 - 1.0;
        nm.xy *= (u_mat_class == 0) ? 0.22 : 0.85;
        N = normalize(T * nm.x + B * nm.y + N * max(nm.z, 0.15));
    }

    vec3 V = normalize(u_cam_pos - v_world_pos);
    vec3 L = normalize(u_sun_dir);
    // Soft frontal idol beauty fill light from camera direction so face is ALWAYS radiant even when backlit!
    vec3 L_beauty = normalize(V * 0.75 + vec3(0.0, 0.45, 0.0));
    vec3 H = normalize(L + V);
    vec3 H_b = normalize(L_beauty + V);

    float NdotL = dot(N, L);
    float NdotV = max(dot(N, V), 0.001);
    float NdotH = max(dot(N, H), 0.0);
    float sh = mix(0.62, 1.0, calc_char_shadow(v_light_pos, N, L));

    vec3 ambient = mix(vec3(0.24, 0.22, 0.30), vec3(0.42, 0.62, 0.90), N.y * 0.5 + 0.5);
    float beauty_w = clamp((dot(N, L_beauty) + 0.35) / 1.35, 0.0, 1.0);
    float fres = pow(1.0 - NdotV, 4.0);
    float rim = pow(1.0 - NdotV, 3.2) * clamp(dot(N, vec3(-L.x, 0.5, -L.z)) * 0.5 + 0.65, 0.0, 1.0);
    vec3 spec_map = (u_has_spec == 1) ? pow(max(texture(u_spec, v_uv).rgb, vec3(0.0)), vec3(2.2)) : vec3(0.04);

    vec3 color = vec3(0.0);

    if (u_mat_class == 0) {
        // Skin: radiant warm porcelain-peach anime idol SSS (Zero greyness!)
        float wrap = clamp((NdotL + 0.45) / 1.45, 0.0, 1.0);
        float sss = pow(clamp(1.0 - abs(NdotL), 0.0, 1.0), 2.4) * 0.22;
        vec3 sss_col = vec3(1.0, 0.42, 0.38) * sss;
        vec3 direct = u_sun_color * (wrap * 0.78 * sh + sss_col) + vec3(0.55, 0.50, 0.50) * beauty_w * 0.65;
        vec3 skin_albedo = albedo * vec3(1.04, 0.97, 0.94);
        color = skin_albedo * (ambient * 0.42 + direct) + vec3(1.0, 0.92, 0.96) * rim * 0.28 * skin_albedo;
    } else if (u_mat_class == 1) {
        // Hair: DEEP luscious chestnut-auburn brown with crisp Future Tone golden-auburn angel ring!
        vec3 hair_albedo = albedo * vec3(1.12, 0.90, 0.82); // warm chestnut richness
        float wrap = clamp((NdotL + 0.25) / 1.25, 0.0, 1.0);
        vec3 T_h = normalize(B);
        float td1 = dot(normalize(T_h + N * 0.16), H);
        float td2 = dot(normalize(T_h - N * 0.12), H_b);
        float aniso1 = pow(sqrt(max(1.0 - td1 * td1, 0.0)), 110.0);
        float aniso2 = pow(sqrt(max(1.0 - td2 * td2, 0.0)), 64.0);
        float sm = clamp(spec_map.r * 4.5 + 0.18, 0.15, 1.0);
        vec3 hspec = vec3(0.95, 0.68, 0.56) * (aniso1 * 0.28 + aniso2 * 0.12) * sm;
        vec3 hrim = vec3(0.90, 0.65, 0.62) * rim * 0.18;
        color = hair_albedo * (ambient * 0.28 + u_sun_color * wrap * 0.95 * sh + vec3(0.45, 0.42, 0.44) * beauty_w * 0.55) + hspec + hrim;
    } else if (u_mat_class == 2) {
        // Eyes: crystal-clear luminous sapphire iris with radiant studio catchlight
        float wrap = clamp((NdotL + 0.55) / 1.55, 0.0, 1.0);
        float catch1 = pow(NdotH, 160.0) * 1.4 + pow(max(dot(N, H_b), 0.0), 140.0) * 0.9;
        color = albedo * (ambient * 0.55 + u_sun_color * wrap * 0.72 + vec3(0.50) * beauty_w * 0.65) + vec3(1.3) * catch1;
    } else if (u_mat_class == 4) {
        // Polished dark silver / titanium crown & boot heels
        float diff = max(NdotL, 0.0);
        float spec = pow(NdotH, 96.0) * 1.8 * sh + pow(max(dot(N, H_b), 0.0), 72.0) * 0.5;
        vec3 R = reflect(-V, N);
        vec3 env_c = mix(vec3(0.06, 0.10, 0.20), vec3(0.70, 0.85, 1.0), smoothstep(-0.2, 0.7, R.y));
        color = albedo * (ambient * 0.25 + u_sun_color * diff * 0.55 * sh) + mix(albedo * 2.0, vec3(0.9, 0.94, 1.0), 0.55) * (env_c * (0.20 + 0.65 * fres) + u_sun_color * spec);
    } else if (u_mat_class == 5) {
        // Deep royal-sapphire crystal jacket, boots, gloves & jet-black pleated skirt1!
        float diff = clamp((NdotL + 0.12) / 1.12, 0.0, 1.0);
        float sm = clamp(spec_map.r * 2.8 + 0.10, 0.06, 1.0);
        float spec = pow(NdotH, 68.0) * 0.85 * sm * sh + pow(max(dot(N, H_b), 0.0), 48.0) * 0.22 * sm;
        vec3 refl_col = vec3(0.0);
        if (u_has_refl == 1) {
            vec4 rm = texture(u_refl, v_uv);
            vec3 R = reflect(-V, N);
            vec3 env_c = mix(vec3(0.04, 0.10, 0.28), vec3(0.68, 0.86, 1.0), smoothstep(-0.25, 0.75, R.y));
            // Strictly grazing Fresnel reflection -> deep royal blue stays jewel-rich!
            refl_col = pow(max(rm.rgb, vec3(0.0)), vec3(2.2)) * env_c * (0.02 + 0.68 * fres) * (0.25 + 0.75 * rm.a);
        }
        vec3 rim_c = mix(albedo * 2.4, vec3(0.55, 0.82, 1.0), 0.55) * rim * 0.34;
        color = albedo * (ambient * 0.30 + u_sun_color * diff * 1.15 * sh + vec3(0.45, 0.48, 0.58) * beauty_w * 0.42)
              + u_sun_color * spec * mix(albedo * 2.5, vec3(1.0), 0.55) + refl_col + rim_c;
    } else if (u_mat_class == 7) {
        // Lashes, eyebrows, eyelid creases
        color = albedo * (0.35 + 0.55 * beauty_w);
    } else {
        // Pink sakura frills, stockings, feathers, mouth
        float diff = clamp((NdotL + 0.20) / 1.20, 0.0, 1.0);
        float spec = pow(NdotH, 36.0) * 0.22 * (spec_map.r * 2.2 + 0.06);
        vec3 rim_c = vec3(1.0, 0.86, 0.95) * rim * 0.26 * (albedo + 0.04);
        color = albedo * (ambient * 0.35 + u_sun_color * diff * 1.02 * sh + vec3(0.48, 0.46, 0.50) * beauty_w * 0.48)
              + u_sun_color * spec + rim_c;
    }

    fragColor = vec4(color, alpha);
}
"""

PARTICLE_VS = """#version 330 core
layout(location = 0) in vec2 in_corner; // [-0.5..0.5]
layout(location = 1) in vec3 in_pos;
layout(location = 2) in float in_size;
layout(location = 3) in float in_rot;
layout(location = 4) in vec4 in_col;

uniform mat4 u_view;
uniform mat4 u_proj;
uniform vec3 u_cam_right;
uniform vec3 u_cam_up;

out vec2 v_uv;
out vec4 v_col;

void main() {
    float c = cos(in_rot);
    float s = sin(in_rot);
    vec2 r = vec2(in_corner.x * c - in_corner.y * s, in_corner.x * s + in_corner.y * c) * in_size;
    vec3 wp = in_pos + u_cam_right * r.x + u_cam_up * r.y;
    v_uv = in_corner + 0.5;
    v_col = in_col;
    gl_Position = u_proj * u_view * vec4(wp, 1.0);
}
"""

PARTICLE_FS = """#version 330 core
in vec2 v_uv;
in vec4 v_col;
uniform sampler2D u_tex;
out vec4 fragColor;
void main() {
    vec4 s = texture(u_tex, v_uv);
    float a = s.a * v_col.a;
    if (a < 0.02) discard;
    fragColor = vec4(pow(s.rgb, vec3(2.2)) * v_col.rgb, a);
}
"""

POST_VS = """#version 330 core
layout(location = 0) in vec2 in_p;
out vec2 v_uv;
void main() {
    v_uv = in_p * 0.5 + 0.5;
    gl_Position = vec4(in_p, 0.0, 1.0);
}
"""

BLOOM_EXTRACT_FS = """#version 330 core
in vec2 v_uv;
uniform sampler2D u_hdr;
out vec4 fragColor;
void main() {
    vec3 c = texture(u_hdr, v_uv).rgb;
    float lum = dot(c, vec3(0.2126, 0.7152, 0.0722));
    float w = smoothstep(1.32, 2.25, lum);
    fragColor = vec4(c * w, 1.0);
}
"""

BLUR_FS = """#version 330 core
in vec2 v_uv;
uniform sampler2D u_tex;
uniform vec2 u_dir;
out vec4 fragColor;
void main() {
    vec2 ts = 1.0 / vec2(textureSize(u_tex, 0));
    float w[5] = float[](0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);
    vec3 sum = texture(u_tex, v_uv).rgb * w[0];
    for (int i = 1; i < 5; ++i) {
        vec2 off = u_dir * ts * float(i) * 1.6;
        sum += texture(u_tex, v_uv + off).rgb * w[i];
        sum += texture(u_tex, v_uv - off).rgb * w[i];
    }
    fragColor = vec4(sum, 1.0);
}
"""

TONEMAP_FS = """#version 330 core
in vec2 v_uv;
uniform sampler2D u_hdr;
uniform sampler2D u_bloom;
uniform sampler2D u_title_tex;
uniform float u_title_alpha;
uniform float u_fade; // 1.0 = normal, 0.0 = fade to white/pearl
uniform vec3 u_fade_col;
out vec4 fragColor;

vec3 aces(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

vec3 sample_fxaa_hdr(sampler2D tex, vec2 uv) {
    vec2 px = 1.0 / vec2(textureSize(tex, 0));
    vec3 rgbM  = texture(tex, uv).rgb;
    vec3 rgbNW = texture(tex, uv + vec2(-px.x, -px.y)).rgb;
    vec3 rgbNE = texture(tex, uv + vec2( px.x, -px.y)).rgb;
    vec3 rgbSW = texture(tex, uv + vec2(-px.x,  px.y)).rgb;
    vec3 rgbSE = texture(tex, uv + vec2( px.x,  px.y)).rgb;
    vec3 lumaW = vec3(0.299, 0.587, 0.114);
    float lM  = dot(rgbM,  lumaW);
    float lNW = dot(rgbNW, lumaW);
    float lNE = dot(rgbNE, lumaW);
    float lSW = dot(rgbSW, lumaW);
    float lSE = dot(rgbSE, lumaW);
    float lMin = min(lM, min(min(lNW, lNE), min(lSW, lSE)));
    float lMax = max(lM, max(max(lNW, lNE), max(lSW, lSE)));
    float contrast = lMax - lMin;
    if (contrast < max(0.05, lMax * 0.12)) return rgbM;
    vec2 dir;
    dir.x = -((lNW + lNE) - (lSW + lSE));
    dir.y =  ((lNW + lSW) - (lNE + lSE));
    float dirReduce = max((lNW + lNE + lSW + lSE) * 0.03125, 0.0078125);
    float rcpDirMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + dirReduce);
    dir = clamp(dir * rcpDirMin, vec2(-4.0), vec2(4.0)) * px;
    vec3 rgbA = 0.5 * (texture(tex, uv + dir * (1.0/3.0 - 0.5)).rgb + texture(tex, uv + dir * (2.0/3.0 - 0.5)).rgb);
    vec3 rgbB = rgbA * 0.5 + 0.25 * (texture(tex, uv + dir * -0.5).rgb + texture(tex, uv + dir * 0.5).rgb);
    float lB = dot(rgbB, lumaW);
    return (lB < lMin || lB > lMax) ? rgbA : rgbB;
}

void main() {
    vec3 hdr = sample_fxaa_hdr(u_hdr, v_uv);
    vec3 bloom = texture(u_bloom, v_uv).rgb;
    vec3 col = hdr + bloom * 0.28;

    // Cinematic East-Asian idol Filmic ACES tonemap
    vec3 mapped = aces(col * 1.06);
    // Crisp vibrance boost preserving pure whites & rich jewel blues/pinks
    float lum = dot(mapped, vec3(0.2126, 0.7152, 0.0722));
    mapped = clamp(mix(vec3(lum), mapped, 1.15), 0.0, 1.0);
    // Gentle artistic edge vignette
    vec2 d = (v_uv - 0.5) * vec2(1.12, 1.0);
    float vig = 1.0 - dot(d, d) * 0.24;
    mapped *= clamp(vig, 0.78, 1.0);

    vec3 srgb = pow(max(mapped, vec3(0.0)), vec3(1.0 / 2.2));

    // Title overlay ("Ethereal Day")
    if (u_title_alpha > 0.005) {
        vec4 title_s = texture(u_title_tex, vec2(v_uv.x, 1.0 - v_uv.y));
        srgb = mix(srgb, title_s.rgb, title_s.a * u_title_alpha);
    }

    // Smooth opening/closing fade
    srgb = mix(u_fade_col, srgb, clamp(u_fade, 0.0, 1.0));
    fragColor = vec4(srgb, 1.0);
}
"""

MAT_CLASS_MAP = {
    'skin': 0, 'hair': 1, 'eye': 2, 'eye_detail': 3, 'metal': 4,
    'gloss_leather': 5, 'gloss_fabric': 5, 'fabric': 6, 'stockings': 6,
    'face_alpha': 7, 'mouth': 8, 'feathers': 9,
}


def create_title_card_image(width=1280, height=720):
    """Craft a luminous crystalline serif title card: 'Ethereal Day' with delicate filigree."""
    im = Image.new('RGBA', (width, height), (0, 0, 0, 0))
    # Soft backlit pearl-pink glow halo layer
    glow = Image.new('RGBA', (width, height), (0, 0, 0, 0))
    dg = ImageDraw.Draw(glow)

    font_paths = [
        '/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf',
        '/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf',
        '/usr/share/fonts/truetype/freefont/FreeSerif.ttf',
    ]
    font_main = None
    font_sub = None
    for fp in font_paths:
        if os.path.exists(fp):
            font_main = ImageFont.truetype(fp, 86)
            font_sub = ImageFont.truetype(fp, 24)
            break
    if font_main is None:
        font_main = ImageFont.load_default()
        font_sub = ImageFont.load_default()

    title = "Ethereal Day"
    sub = "ULTIMATE IDOL : MEGA STAR PRO  •  MEIKO"

    bbox = dg.textbbox((0, 0), title, font=font_main)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    tx = (width - tw) // 2
    ty = int(height * 0.34)

    # Outer luminous rose-gold & azure aura behind title
    dg.text((tx, ty), title, font=font_main, fill=(255, 165, 215, 220))
    dg.text((tx, ty + 2), title, font=font_main, fill=(130, 220, 255, 180))
    # Decorative delicate horizontal crystal filigree line + central diamond star
    ly = ty + th + 26
    dg.line([(width // 2 - 260, ly), (width // 2 + 260, ly)], fill=(255, 195, 230, 210), width=4)
    glow = glow.filter(ImageFilter.GaussianBlur(radius=11))

    im = Image.alpha_composite(im, glow)
    draw = ImageDraw.Draw(im)

    # Crisp subtle drop shadow for maximum daytime legibility over bright sky
    draw.text((tx + 2, ty + 3), title, font=font_main, fill=(38, 52, 96, 130))
    # Pure pearlescent white main text
    draw.text((tx, ty), title, font=font_main, fill=(255, 252, 255, 255))

    # Crisp filigree line + diamond crystal emblem
    draw.line([(width // 2 - 250, ly), (width // 2 - 18, ly)], fill=(255, 248, 252, 235), width=2)
    draw.line([(width // 2 + 18, ly), (width // 2 + 250, ly)], fill=(255, 248, 252, 235), width=2)
    cx = width // 2
    draw.polygon([(cx, ly - 9), (cx + 9, ly), (cx, ly + 9), (cx - 9, ly)], fill=(255, 224, 244, 255))
    draw.polygon([(cx, ly - 5), (cx + 5, ly), (cx, ly + 5), (cx - 5, ly)], fill=(255, 255, 255, 255))

    # Elegant subtitle with spaced lettering
    sb = draw.textbbox((0, 0), sub, font=font_sub)
    sw = sb[2] - sb[0]
    sx = (width - sw) // 2
    sy = ly + 18
    draw.text((sx + 1, sy + 2), sub, font=font_sub, fill=(35, 50, 92, 135))
    draw.text((sx, sy), sub, font=font_sub, fill=(246, 248, 255, 235))
    return im


class EtherealRenderer:
    """Complete self-contained headless OpenGL 4.5 renderer for Ethereal Day."""

    def __init__(self, width=1280, height=720, meiko_dir='/tmp/assets/meiko',
                 tex_dir='/tmp/workspace/ut-msp-game/dev-resources/ethereal-day/textures',
                 msaa=0, shadow_size=1024):
        self.W = width
        self.H = height
        self.meiko_dir = meiko_dir
        self.tex_dir = tex_dir

        self.ctx = moderngl.create_standalone_context(backend='egl')
        self.ctx.enable(moderngl.DEPTH_TEST | moderngl.BLEND)
        self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)

        # Framebuffers
        self.shadow_size = shadow_size
        self.shadow_depth = self.ctx.depth_texture((self.shadow_size, self.shadow_size))
        self.shadow_depth.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.shadow_depth.repeat_x = False
        self.shadow_depth.repeat_y = False
        self.shadow_fbo = self.ctx.framebuffer(depth_attachment=self.shadow_depth)

        self.msaa = msaa
        self.hdr_tex = self.ctx.texture((width, height), 4, dtype='f2')
        self.hdr_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.hdr_tex.repeat_x = False
        self.hdr_tex.repeat_y = False
        if msaa > 0:
            self.hdr_msaa_col = self.ctx.renderbuffer((width, height), components=4, samples=msaa, dtype='f2')
            self.hdr_msaa_dep = self.ctx.depth_renderbuffer((width, height), samples=msaa)
            self.hdr_msaa_fbo = self.ctx.framebuffer(color_attachments=[self.hdr_msaa_col], depth_attachment=self.hdr_msaa_dep)
            self.hdr_resolve_fbo = self.ctx.framebuffer(color_attachments=[self.hdr_tex])
        else:
            self.hdr_dep = self.ctx.depth_renderbuffer((width, height), samples=0)
            self.hdr_msaa_fbo = self.ctx.framebuffer(color_attachments=[self.hdr_tex], depth_attachment=self.hdr_dep)
            self.hdr_resolve_fbo = None

        # Quarter-res Bloom ping-pong FBOs
        bw, bh = width // 4, height // 4
        self.bloom_tex_a = self.ctx.texture((bw, bh), 4, dtype='f2')
        self.bloom_tex_a.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.bloom_tex_a.repeat_x = False
        self.bloom_tex_a.repeat_y = False
        self.bloom_fbo_a = self.ctx.framebuffer(color_attachments=[self.bloom_tex_a])

        self.bloom_tex_b = self.ctx.texture((bw, bh), 4, dtype='f2')
        self.bloom_tex_b.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.bloom_tex_b.repeat_x = False
        self.bloom_tex_b.repeat_y = False
        self.bloom_fbo_b = self.ctx.framebuffer(color_attachments=[self.bloom_tex_b])

        # Final LDR output FBO (uint8 RGB)
        self.out_fbo = self.ctx.simple_framebuffer((width, height), components=3, samples=0)

        # Compile programs
        self.prog_shadow_static = self.ctx.program(vertex_shader=SHADOW_STATIC_VS, fragment_shader=SHADOW_FS)
        self.prog_shadow_skin = self.ctx.program(vertex_shader=SHADOW_SKIN_VS, fragment_shader=SHADOW_FS)
        self.prog_sky = self.ctx.program(vertex_shader=SKY_VS, fragment_shader=SKY_FS)
        self.prog_world = self.ctx.program(vertex_shader=WORLD_VS, fragment_shader=WORLD_FS)
        self.prog_char = self.ctx.program(vertex_shader=CHAR_VS, fragment_shader=CHAR_FS)
        self.prog_part = self.ctx.program(vertex_shader=PARTICLE_VS, fragment_shader=PARTICLE_FS)
        self.prog_bloom_ex = self.ctx.program(vertex_shader=POST_VS, fragment_shader=BLOOM_EXTRACT_FS)
        self.prog_blur = self.ctx.program(vertex_shader=POST_VS, fragment_shader=BLUR_FS)
        self.prog_tonemap = self.ctx.program(vertex_shader=POST_VS, fragment_shader=TONEMAP_FS)

        # Fullscreen quad
        quad_vbo = self.ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype=np.float32).tobytes())
        self.vao_sky = self.ctx.simple_vertex_array(self.prog_sky, quad_vbo, 'in_p')
        self.vao_bloom_ex = self.ctx.simple_vertex_array(self.prog_bloom_ex, quad_vbo, 'in_p')
        self.vao_blur = self.ctx.simple_vertex_array(self.prog_blur, quad_vbo, 'in_p')
        self.vao_tonemap = self.ctx.simple_vertex_array(self.prog_tonemap, quad_vbo, 'in_p')

        self.tex_cache = {}
        self.white_tex = self.ctx.texture((2, 2), 4, bytes([255] * 16))

        # Load sky & title textures
        self.sky_tex = self._load_tex(os.path.join(tex_dir, 'sky_panorama.png'), repeat_y=False)
        title_im = create_title_card_image(width, height)
        self.title_tex = self.ctx.texture(title_im.size, 4, title_im.tobytes())
        self.title_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.title_tex.repeat_x = False
        self.title_tex.repeat_y = False

        # Load particle sprites
        self.petal_tex = self._load_tex(os.path.join(tex_dir, 'petal_sprite_rgba.png'), repeat_x=False, repeat_y=False)
        self.sparkle_tex = self._load_tex(os.path.join(tex_dir, 'sparkle_sprite_rgba.png'), repeat_x=False, repeat_y=False)
        self._init_particles()

        # Load MEIKO & World
        self.model = load_xps_model(os.path.join(meiko_dir, 'meiko.mesh.ascii'))
        self._upload_meiko()
        self._upload_world()
        self._upload_dynamic_props()

        # Constant sun direction matching sky_panorama.png
        sd = np.array([0.74, 0.54, 0.40], dtype=np.float32)
        self.sun_dir = sd / np.linalg.norm(sd)

    def _load_tex(self, path, repeat_x=True, repeat_y=True):
        if not path or not os.path.exists(path):
            return None
        key = (path, repeat_x, repeat_y)
        if key in self.tex_cache:
            return self.tex_cache[key]
        im = Image.open(path).convert('RGBA')
        tex = self.ctx.texture(im.size, 4, im.tobytes())
        tex.build_mipmaps()
        tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        tex.repeat_x = repeat_x
        tex.repeat_y = repeat_y
        self.tex_cache[key] = tex
        return tex

    def _upload_meiko(self):
        self.char_meshes = []
        for m in self.model['meshes']:
            is_blush = ('Face|Blush' in m['name'])
            if not m['default_visible'] and not is_blush:
                continue
            f_arr = np.concatenate([m['pos'], m['nrm'], m['tan'], m['uv'], m['bone_wgt']], axis=1).astype(np.float32)
            i_arr = m['bone_idx'].astype(np.int32)
            vbo_f = self.ctx.buffer(f_arr.tobytes())
            vbo_i = self.ctx.buffer(i_arr.tobytes())
            ibo = self.ctx.buffer(m['indices'].astype(np.uint32).tobytes())
            vao = self.ctx.vertex_array(
                self.prog_char,
                [(vbo_f, '3f 3f 4f 2f 4f', 'in_pos', 'in_nrm', 'in_tan', 'in_uv', 'in_bwgt'),
                 (vbo_i, '4i', 'in_bidx')],
                index_buffer=ibo,
            )
            vao_sh = self.ctx.vertex_array(
                self.prog_shadow_skin,
                [(vbo_f, '3f 28x 2f 4f', 'in_pos', 'in_uv', 'in_bwgt'),
                 (vbo_i, '4i', 'in_bidx')],
                index_buffer=ibo,
            )
            ad = self.meiko_dir
            self.char_meshes.append({
                'meta': m,
                'is_blush': is_blush,
                'vao': vao,
                'vao_sh': vao_sh,
                't_diff': self._load_tex(os.path.join(ad, m['diffuse_tex'])) if m['diffuse_tex'] else None,
                't_lm': self._load_tex(os.path.join(ad, m['lightmap_tex'])) if m['lightmap_tex'] else None,
                't_nrm': self._load_tex(os.path.join(ad, m['normal_tex'])) if m['normal_tex'] else None,
                't_spc': self._load_tex(os.path.join(ad, m['spec_tex'])) if m['spec_tex'] else None,
                't_rfl': self._load_tex(os.path.join(ad, m['refl_tex'])) if m['refl_tex'] else None,
                't_env': self._load_tex(os.path.join(ad, m['env_tex'])) if m['env_tex'] else None,
            })

    def _upload_world(self):
        td = self.tex_dir
        world_batches = build_stage_and_city()

        # Material config table: (diffuse, normal, spec, emissive, mode, tint, em_col, em_boost, rough, refl, cutout, opacity, wind)
        mat_cfg = {
            'plaza_marble':    ('plaza_marble_diffuse.png', 'plaza_marble_normal.png', 'plaza_marble_spec.png', 'plaza_marble_emissive.png', 0, (1.0, 1.0, 1.0), (0,0,0), 1.4, 0.20, 0.55, 0.0, 1.0, 0),
            'stage_medallion': ('stage_medallion_diffuse.png', 'stage_medallion_normal.png', 'stage_medallion_spec.png', 'stage_medallion_emissive.png', 0, (1.0, 1.0, 1.0), (0,0,0), 1.85, 0.14, 0.68, 0.0, 1.0, 0),
            'white_ceramic':   ('white_ceramic_diffuse.png', 'white_ceramic_normal.png', 'white_ceramic_spec.png', None, 0, (1.0, 1.0, 1.0), (0,0,0), 0.0, 0.34, 0.28, 0.0, 1.0, 0),
            'mirrors_glass':   ('mirrors_glass_diffuse.png', 'mirrors_glass_normal.png', 'mirrors_glass_spec.png', 'mirrors_glass_emissive.png', 0, (1.0, 1.0, 1.0), (0,0,0), 1.35, 0.10, 0.82, 0.0, 1.0, 0),
            'palace_marble':   ('palace_marble_diffuse.png', 'palace_marble_normal.png', 'palace_marble_spec.png', 'palace_marble_emissive.png', 0, (1.02, 0.94, 0.99), (0,0,0), 0.95, 0.30, 0.25, 0.0, 1.0, 0),
            'palace_roof':     ('palace_roof_diffuse.png', 'palace_roof_normal.png', None, 'palace_roof_emissive.png', 5, (1.06, 0.86, 0.98), (0,0,0), 0.55, 0.18, 0.42, 0.0, 1.0, 0),
            'bark':            ('tree_bark_diffuse.png', 'tree_bark_normal.png', None, None, 0, (1.0, 1.0, 1.0), (0,0,0), 0.0, 0.78, 0.05, 0.0, 1.0, 0),
            'sakura_cards':    ('sakura_cluster_rgba.png', None, None, None, 1, (1.02, 0.99, 1.0), (0,0,0), 0.0, 0.6, 0.0, 0.42, 1.0, 1),
            'emerald_cards':   ('foliage_cluster_rgba.png', None, None, None, 1, (1.0, 1.02, 0.98), (0,0,0), 0.0, 0.6, 0.0, 0.42, 1.0, 1),
            'water':           (None, None, None, None, 2, (1.0, 1.0, 1.0), (0,0,0), 0.0, 0.05, 0.95, 0.0, 0.92, 0),
            'glass_rail':      (None, None, None, None, 4, (1.0, 1.0, 1.0), (0,0,0), 0.0, 0.08, 0.9, 0.0, 0.35, 0),
            'glow_cyan':       (None, None, None, None, 3, (1.0, 1.0, 1.0), (0.28, 0.92, 1.25), 1.65, 0.1, 0.0, 0.0, 1.0, 0),
            'glow_pink':       (None, None, None, None, 3, (1.0, 1.0, 1.0), (1.30, 0.48, 0.92), 1.65, 0.1, 0.0, 0.0, 1.0, 0),
            'glow_gold':       (None, None, None, None, 3, (1.0, 1.0, 1.0), (1.35, 1.02, 0.56), 1.55, 0.1, 0.0, 0.0, 1.0, 0),
        }

        self.world_opaque = []
        self.world_trans = []
        for mat, b in world_batches.items():
            cfg = mat_cfg[mat]
            f_arr = np.concatenate([b['pos'], b['nrm'], b['tan'], b['uv']], axis=1).astype(np.float32)
            vbo = self.ctx.buffer(f_arr.tobytes())
            ibo = self.ctx.buffer(b['indices'].astype(np.uint32).tobytes())
            vao = self.ctx.vertex_array(self.prog_world, [(vbo, '3f 3f 4f 2f', 'in_pos', 'in_nrm', 'in_tan', 'in_uv')], index_buffer=ibo)
            vao_sh = self.ctx.vertex_array(self.prog_shadow_static, [(vbo, '3f 28x 2f', 'in_pos', 'in_uv')], index_buffer=ibo)
            item = {
                'name': mat, 'vao': vao, 'vao_sh': vao_sh,
                't_diff': self._load_tex(os.path.join(td, cfg[0])) if cfg[0] else None,
                't_nrm': self._load_tex(os.path.join(td, cfg[1])) if cfg[1] else None,
                't_spc': self._load_tex(os.path.join(td, cfg[2])) if cfg[2] else None,
                't_em': self._load_tex(os.path.join(td, cfg[3])) if cfg[3] else None,
                'mode': cfg[4], 'tint': cfg[5], 'em_col': cfg[6], 'em_boost': cfg[7],
                'rough': cfg[8], 'refl': cfg[9], 'cutout': cfg[10], 'opacity': cfg[11], 'wind': cfg[12],
            }
            if mat in ('water', 'glass_rail'):
                self.world_trans.append(item)
            else:
                self.world_opaque.append(item)

    def _upload_dynamic_props(self):
        """Animated sleek Dragon Ball / Mirror's Edge maglev sky-trains & rotating PSO2 chorus halo rings."""
        from world_builder import MeshBuilder
        # Sleek capsule sky-train carriage (glowing white-cyan streak)
        mb_t = MeshBuilder()
        mb_t.add_box('glow_cyan', (0, 0, 0), (14.0, 1.5, 2.2))
        bt = mb_t.finalize()['glow_cyan']
        f_arr = np.concatenate([bt['pos'], bt['nrm'], bt['tan'], bt['uv']], axis=1).astype(np.float32)
        self.train_vao = self.ctx.vertex_array(
            self.prog_world,
            [(self.ctx.buffer(f_arr.tobytes()), '3f 3f 4f 2f', 'in_pos', 'in_nrm', 'in_tan', 'in_uv')],
            index_buffer=self.ctx.buffer(bt['indices'].astype(np.uint32).tobytes()),
        )

        # Dynamic rotating golden-pink holographic dance ring centered under MEIKO during choruses
        mb_r = MeshBuilder()
        mb_r.add_torus_ring('glow_pink', (0, 0, 0), 2.1, 0.032, segs_u=48, segs_v=6)
        mb_r.add_torus_ring('glow_pink', (0, 0.06, 0), 2.45, 0.018, segs_u=48, segs_v=6)
        br = mb_r.finalize()['glow_pink']
        f_r = np.concatenate([br['pos'], br['nrm'], br['tan'], br['uv']], axis=1).astype(np.float32)
        self.ring_vao = self.ctx.vertex_array(
            self.prog_world,
            [(self.ctx.buffer(f_r.tobytes()), '3f 3f 4f 2f', 'in_pos', 'in_nrm', 'in_tan', 'in_uv')],
            index_buffer=self.ctx.buffer(br['indices'].astype(np.uint32).tobytes()),
        )

    def _init_particles(self):
        """Pre-seed deterministic 3D tumbling sakura petals & rising luminous stardust motes."""
        rng = np.random.default_rng(777)
        self.n_petals = 220
        self.petal_seed = np.column_stack([
            rng.uniform(-22.0, 26.0, self.n_petals),  # x0
            rng.uniform(0.5, 13.0, self.n_petals),    # y0
            rng.uniform(-18.0, 28.0, self.n_petals),  # z0
            rng.uniform(0.35, 0.85, self.n_petals),   # fall speed
            rng.uniform(0.0, 6.28, self.n_petals),    # phase
            rng.uniform(0.07, 0.14, self.n_petals),   # size
        ]).astype(np.float32)

        self.n_motes = 180
        self.mote_seed = np.column_stack([
            rng.uniform(-20.0, 24.0, self.n_motes),
            rng.uniform(0.2, 11.0, self.n_motes),
            rng.uniform(-16.0, 28.0, self.n_motes),
            rng.uniform(0.25, 0.70, self.n_motes),
            rng.uniform(0.0, 6.28, self.n_motes),
            rng.uniform(0.08, 0.22, self.n_motes),
            rng.integers(0, 3, self.n_motes),  # color id: cyan / pink / gold
        ]).astype(np.float32)

        quad = np.array([-0.5, -0.5, 0.5, -0.5, -0.5, 0.5, 0.5, 0.5], dtype=np.float32)
        self.part_quad_vbo = self.ctx.buffer(quad.tobytes())
        self.part_inst_vbo = self.ctx.buffer(reserve=max(self.n_petals, self.n_motes) * 9 * 4)
        self.part_vao = self.ctx.vertex_array(
            self.prog_part,
            [
                (self.part_quad_vbo, '2f', 'in_corner'),
                (self.part_inst_vbo, '3f 1f 1f 4f/i', 'in_pos', 'in_size', 'in_rot', 'in_col'),
            ],
        )

    def render_frame(self, cam_eye, cam_target, fov_deg, bone_mats, char_world_pos,
                     time_sec=0.0, beat_pulse=0.0, energy=0.5, blush_alpha=0.18,
                     title_alpha=0.0, fade=1.0, fade_col=(0.98, 0.99, 1.0)):
        """Render one full 720p HDR+Shadow+Bloom+ACES frame and return RGB bytes (top-down)."""
        eye = np.asarray(cam_eye, dtype=np.float32)
        target = np.asarray(cam_target, dtype=np.float32)
        view = look_at(eye, target)
        proj = perspective(fov_deg, self.W / self.H, 0.12, 650.0)
        vp = proj @ view
        inv_vp = np.linalg.inv(vp).astype(np.float32)

        # Light frustum centered tightly around MEIKO for razor-sharp character & stage shadows
        cx, cy, cz = float(char_world_pos[0]), float(char_world_pos[1]), float(char_world_pos[2])
        light_target = np.array([cx, cy + 1.0, cz], dtype=np.float32)
        light_eye = light_target + self.sun_dir * 38.0
        light_view = look_at(light_eye, light_target)
        light_proj = ortho(-18.0, 18.0, -18.0, 18.0, 2.0, 82.0)
        light_vp = (light_proj @ light_view).astype(np.float32)

        bones_gl = np.transpose(bone_mats, (0, 2, 1)).astype(np.float32).tobytes()
        ident = np.eye(4, dtype=np.float32).tobytes()
        sun_col = (1.58, 1.46, 1.38)
        em_pulse = 1.0 + 0.38 * beat_pulse

        # ---------------------------------------------------------------------
        # PASS 1: 2048x2048 PCF Shadow Map
        # ---------------------------------------------------------------------
        self.shadow_fbo.use()
        self.ctx.viewport = (0, 0, self.shadow_size, self.shadow_size)
        self.ctx.clear(depth=1.0)
        self.ctx.depth_mask = True
        self.ctx.disable(moderngl.BLEND)

        self.prog_shadow_static['u_light_vp'].write(light_vp.T.tobytes())
        self.prog_shadow_static['u_model'].write(ident)
        for item in self.world_opaque:
            if item['mode'] == 3:
                continue
            (item['t_diff'] or self.white_tex).use(0)
            self.prog_shadow_static['u_diffuse'].value = 0
            self.prog_shadow_static['u_alpha_cutout'].value = item['cutout']
            item['vao_sh'].render()

        self.prog_shadow_skin['u_light_vp'].write(light_vp.T.tobytes())
        self.prog_shadow_skin['u_bones'].write(bones_gl)
        for cm in self.char_meshes:
            if cm['is_blush'] or cm['meta']['alpha_mode'] == 'blend':
                continue
            (cm['t_diff'] or self.white_tex).use(0)
            self.prog_shadow_skin['u_diffuse'].value = 0
            self.prog_shadow_skin['u_alpha_cutout'].value = 0.35 if cm['meta']['alpha_mode'] == 'cutout_blend' else 0.0
            cm['vao_sh'].render()

        # ---------------------------------------------------------------------
        # PASS 2: Main 4x MSAA HDR Scene
        # ---------------------------------------------------------------------
        self.hdr_msaa_fbo.use()
        self.ctx.viewport = (0, 0, self.W, self.H)
        self.ctx.clear(0.4, 0.7, 0.95, 1.0, depth=1.0)
        self.ctx.enable(moderngl.BLEND)

        # 2a. Sky Dome
        self.ctx.depth_mask = False
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.sky_tex.use(0)
        self.prog_sky['u_sky_tex'].value = 0
        self.prog_sky['u_inv_vp'].write(inv_vp.T.tobytes())
        self.prog_sky['u_cam_pos'].value = tuple(eye)
        self.prog_sky['u_time'].value = float(time_sec)
        self.vao_sky.render(moderngl.TRIANGLE_STRIP)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.depth_mask = True

        # 2b. World Opaque Geometry
        pw = self.prog_world
        pw['u_model'].write(ident)
        pw['u_view'].write(view.T.tobytes())
        pw['u_proj'].write(proj.T.tobytes())
        pw['u_light_vp'].write(light_vp.T.tobytes())
        pw['u_cam_pos'].value = tuple(eye)
        pw['u_sun_dir'].value = tuple(self.sun_dir)
        pw['u_sun_color'].value = sun_col
        pw['u_time'].value = float(time_sec)
        self.shadow_depth.use(6)
        pw['u_shadow_map'].value = 6

        for item in self.world_opaque:
            (item['t_diff'] or self.white_tex).use(0)
            (item['t_nrm'] or self.white_tex).use(1)
            (item['t_spc'] or self.white_tex).use(2)
            (item['t_em'] or self.white_tex).use(3)
            pw['u_diffuse'].value = 0
            pw['u_normal'].value = 1
            pw['u_spec'].value = 2
            pw['u_emissive'].value = 3
            pw['u_has_normal'].value = 1 if item['t_nrm'] else 0
            pw['u_has_spec'].value = 1 if item['t_spc'] else 0
            pw['u_has_emissive'].value = 1 if item['t_em'] else 0
            pw['u_mat_mode'].value = item['mode']
            pw['u_tint'].value = item['tint']
            pw['u_emissive_col'].value = item['em_col']
            pw['u_emissive_boost'].value = item['em_boost'] * (em_pulse if item['mode'] == 3 or item['name'] == 'stage_medallion' else 1.0)
            pw['u_roughness'].value = item['rough']
            pw['u_reflectivity'].value = item['refl']
            pw['u_alpha_cutout'].value = item['cutout']
            pw['u_opacity'].value = item['opacity']
            pw['u_wind_flutter'].value = item['wind']
            item['vao'].render()

        # 2c. Animated City Maglev Sky-Trains gliding on elevated circular rings!
        pw['u_has_normal'].value = 0
        pw['u_has_spec'].value = 0
        pw['u_has_emissive'].value = 0
        pw['u_mat_mode'].value = 3
        pw['u_wind_flutter'].value = 0
        pw['u_alpha_cutout'].value = 0.0
        pw['u_opacity'].value = 1.0
        for t_idx, (rad, yc, zc, speed, col_t) in enumerate([
            (58.0, -5.6, 16.0,  0.14, (0.55, 1.15, 1.45)),
            (58.0, -5.6, 16.0,  0.14, (1.35, 0.72, 1.10)),
            (86.0, 15.8, 32.0, -0.10, (0.65, 1.25, 1.45)),
        ]):
            ang = time_sec * speed + t_idx * 2.1
            tx = math.cos(ang) * rad
            tz = zc + math.sin(ang) * rad
            ry = -ang + math.pi * 0.5
            c_r, s_r = math.cos(ry), math.sin(ry)
            M = np.array([
                [ c_r, 0, s_r, tx],
                [   0, 1,   0, yc],
                [-s_r, 0, c_r, tz],
                [   0, 0,   0,  1],
            ], dtype=np.float32)
            pw['u_model'].write(M.T.tobytes())
            pw['u_emissive_col'].value = col_t
            pw['u_emissive_boost'].value = 1.85
            self.train_vao.render()

        # Subtle pulsing holographic PSO2 dance ring around MEIKO during energetic chorus sections
        if energy > 0.45:
            ring_scale = 0.85 + 0.16 * beat_pulse
            ry = time_sec * 0.85
            c_r, s_r = math.cos(ry), math.sin(ry)
            M_r = np.array([
                [ c_r * ring_scale, 0, s_r * ring_scale, cx],
                [                0, 1,                0, cy + 0.04],
                [-s_r * ring_scale, 0, c_r * ring_scale, cz],
                [                0, 0,                0, 1.0],
            ], dtype=np.float32)
            pw['u_model'].write(M_r.T.tobytes())
            pw['u_emissive_col'].value = (0.45, 0.95, 1.30) if (int(time_sec / 4) % 2 == 0) else (1.35, 0.55, 1.00)
            pw['u_emissive_boost'].value = (energy - 0.38) * 2.1 * em_pulse
            self.ring_vao.render()

        pw['u_model'].write(ident)

        # 2d. MEIKO Skinned Character Pass
        pc = self.prog_char
        pc['u_view'].write(view.T.tobytes())
        pc['u_proj'].write(proj.T.tobytes())
        pc['u_light_vp'].write(light_vp.T.tobytes())
        pc['u_bones'].write(bones_gl)
        pc['u_cam_pos'].value = tuple(eye)
        pc['u_sun_dir'].value = tuple(self.sun_dir)
        pc['u_sun_color'].value = sun_col
        self.shadow_depth.use(6)
        pc['u_shadow_map'].value = 6

        opaque_c = [c for c in self.char_meshes if c['meta']['alpha_mode'] == 'opaque' and not c['is_blush']]
        trans_c = [c for c in self.char_meshes if c['meta']['alpha_mode'] != 'opaque' or c['is_blush']]
        trans_c.sort(key=lambda c: 2 if c['is_blush'] else (1 if c['meta']['mat_type'] == 'eye_detail' else 0))

        for group in (opaque_c, trans_c):
            for cm in group:
                if cm['is_blush'] and blush_alpha <= 0.005:
                    continue
                m = cm['meta']
                (cm['t_diff'] or self.white_tex).use(0)
                (cm['t_lm'] or self.white_tex).use(1)
                (cm['t_nrm'] or self.white_tex).use(2)
                (cm['t_spc'] or self.white_tex).use(3)
                (cm['t_rfl'] or self.white_tex).use(4)
                (cm['t_env'] or self.white_tex).use(5)
                pc['u_diffuse'].value = 0
                pc['u_lightmap'].value = 1
                pc['u_normal'].value = 2
                pc['u_spec'].value = 3
                pc['u_refl'].value = 4
                if 'u_env' in pc: pc['u_env'].value = 5
                pc['u_has_lightmap'].value = 1 if cm['t_lm'] else 0
                pc['u_has_normal'].value = 1 if cm['t_nrm'] else 0
                pc['u_has_spec'].value = 1 if cm['t_spc'] else 0
                pc['u_has_refl'].value = 1 if cm['t_rfl'] else 0
                if 'u_has_env' in pc: pc['u_has_env'].value = 1 if cm['t_env'] else 0
                pc['u_mat_class'].value = 10 if cm['is_blush'] else MAT_CLASS_MAP.get(m['mat_type'], 6)
                pc['u_opacity'].value = float(blush_alpha) if cm['is_blush'] else 1.0
                if m['alpha_mode'] == 'opaque' and not cm['is_blush']:
                    self.ctx.depth_mask = True
                    pc['u_alpha_cutout'].value = 0.0
                elif m['alpha_mode'] == 'cutout_blend' and not cm['is_blush']:
                    self.ctx.depth_mask = True
                    pc['u_alpha_cutout'].value = 0.35
                else:
                    self.ctx.depth_mask = False
                    pc['u_alpha_cutout'].value = 0.01
                cm['vao'].render()

        self.ctx.depth_mask = True

        # 2e. Translucent World Surfaces (Water Pools & Glass Balustrades)
        self.ctx.depth_mask = False
        for item in self.world_trans:
            pw['u_mat_mode'].value = item['mode']
            pw['u_has_normal'].value = 0
            pw['u_has_spec'].value = 0
            pw['u_has_emissive'].value = 0
            pw['u_wind_flutter'].value = 0
            pw['u_alpha_cutout'].value = 0.0
            pw['u_opacity'].value = item['opacity']
            item['vao'].render()

        # 2f. 3D VFX Particles: Tumbling Sakura Petals + Luminous Cyan/Pink/Gold Stardust Motes!
        cam_right = view[0, :3]
        cam_up = view[1, :3]
        pp = self.prog_part
        pp['u_view'].write(view.T.tobytes())
        pp['u_proj'].write(proj.T.tobytes())
        pp['u_cam_right'].value = tuple(cam_right)
        pp['u_cam_up'].value = tuple(cam_up)

        # Sakura petals drifting gently on diagonal sky breeze
        ps = self.petal_seed
        px = ((ps[:, 0] + time_sec * 0.65 + np.sin(time_sec * 1.1 + ps[:, 4]) * 1.1 + 22.0) % 48.0) - 22.0
        py = ((ps[:, 1] - time_sec * ps[:, 3]) % 12.5) + 0.15
        pz = ((ps[:, 2] + time_sec * 0.38 + np.cos(time_sec * 0.9 + ps[:, 4]) * 0.9 + 18.0) % 46.0) - 18.0
        prot = time_sec * 2.4 + ps[:, 4]
        inst = np.zeros((self.n_petals, 9), dtype=np.float32)
        inst[:, 0], inst[:, 1], inst[:, 2] = px, py, pz
        inst[:, 3] = ps[:, 5]
        inst[:, 4] = prot
        inst[:, 5:8] = (1.15, 0.95, 1.05)
        inst[:, 8] = 0.92
        self.part_inst_vbo.write(inst.tobytes())
        self.petal_tex.use(0)
        pp['u_tex'].value = 0
        self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
        self.part_vao.render(moderngl.TRIANGLE_STRIP, instances=self.n_petals)

        # Additive luminous photonic stardust motes floating upward!
        ms = self.mote_seed
        mx = ms[:, 0] + np.sin(time_sec * 0.8 + ms[:, 4]) * 0.85
        my = ((ms[:, 1] + time_sec * ms[:, 3]) % 11.5) + 0.15
        mz = ms[:, 2] + np.cos(time_sec * 0.7 + ms[:, 4]) * 0.85
        twinkle = 0.45 + 0.55 * np.sin(time_sec * 3.8 + ms[:, 4] * 2.0)
        m_inst = np.zeros((self.n_motes, 9), dtype=np.float32)
        m_inst[:, 0], m_inst[:, 1], m_inst[:, 2] = mx, my, mz
        m_inst[:, 3] = ms[:, 5] * (0.85 + 0.35 * beat_pulse)
        m_inst[:, 4] = time_sec * 0.7 + ms[:, 4]
        palette = np.array([[0.55, 1.45, 1.85], [1.85, 0.72, 1.35], [1.85, 1.55, 0.85]], dtype=np.float32)
        m_inst[:, 5:8] = palette[ms[:, 6].astype(np.int32)] * (0.7 + 0.7 * energy)
        m_inst[:, 8] = twinkle * (0.55 + 0.45 * energy)
        self.part_inst_vbo.write(m_inst.tobytes())
        self.sparkle_tex.use(0)
        self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE)
        self.part_vao.render(moderngl.TRIANGLE_STRIP, instances=self.n_motes)

        self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
        self.ctx.depth_mask = True

        # ---------------------------------------------------------------------
        # PASS 3: Resolve MSAA HDR -> Dual-Pass Gaussian Bloom
        # ---------------------------------------------------------------------
        if self.hdr_resolve_fbo is not None: self.ctx.copy_framebuffer(self.hdr_resolve_fbo, self.hdr_msaa_fbo)
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.BLEND)

        bw, bh = self.W // 4, self.H // 4
        self.bloom_fbo_a.use()
        self.ctx.viewport = (0, 0, bw, bh)
        self.hdr_tex.use(0)
        self.prog_bloom_ex['u_hdr'].value = 0
        self.vao_bloom_ex.render(moderngl.TRIANGLE_STRIP)

        # Two separable Gaussian blur iterations for wide, silky cinematic glow
        for _ in range(2):
            self.bloom_fbo_b.use()
            self.bloom_tex_a.use(0)
            self.prog_blur['u_tex'].value = 0
            self.prog_blur['u_dir'].value = (1.0, 0.0)
            self.vao_blur.render(moderngl.TRIANGLE_STRIP)

            self.bloom_fbo_a.use()
            self.bloom_tex_b.use(0)
            self.prog_blur['u_tex'].value = 0
            self.prog_blur['u_dir'].value = (0.0, 1.0)
            self.vao_blur.render(moderngl.TRIANGLE_STRIP)

        # ---------------------------------------------------------------------
        # PASS 4: Filmic ACES Tonemap + Vibrance + Title Overlay + Readback
        # ---------------------------------------------------------------------
        self.out_fbo.use()
        self.ctx.viewport = (0, 0, self.W, self.H)
        self.hdr_tex.use(0)
        self.bloom_tex_a.use(1)
        self.title_tex.use(2)
        self.prog_tonemap['u_hdr'].value = 0
        self.prog_tonemap['u_bloom'].value = 1
        self.prog_tonemap['u_title_tex'].value = 2
        self.prog_tonemap['u_title_alpha'].value = float(title_alpha)
        self.prog_tonemap['u_fade'].value = float(fade)
        self.prog_tonemap['u_fade_col'].value = fade_col
        self.vao_tonemap.render(moderngl.TRIANGLE_STRIP)

        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.BLEND)

        raw = self.out_fbo.read(components=3)
        # Flip vertically (OpenGL bottom-up -> image top-down) cleanly via NumPy view
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(self.H, self.W, 3)[::-1].copy()
        return arr


def render_world_previews():
    """Render 4 high-resolution visual preview stills of the 3D open world + MEIKO."""
    import time
    from xps_loader import parse_pose_file, pose_dict_to_indexed

    r = EtherealRenderer(1280, 720, msaa=4)
    pose_dict = parse_pose_file('/tmp/assets/meiko/meiko_pose_future_tone.pose')
    rots, trans = pose_dict_to_indexed(r.model, pose_dict)

    MODEL_SCALE = 0.725

    def make_root_mat(x, y, z, yaw_deg=0.0):
        a = math.radians(yaw_deg)
        c, s = math.cos(a), math.sin(a)
        S = MODEL_SCALE
        return np.array([
            [ c * S, 0, s * S, x],
            [     0, S,     0, y],
            [-s * S, 0, c * S, z],
            [     0, 0,     0, 1],
        ], dtype=np.float32)

    preview_dir = '/tmp/workspace/ut-msp-game/visual-preview'
    os.makedirs(preview_dir, exist_ok=True)

    # 1. Hero Vista Shot: MEIKO on Royal Vista Overlook framing the Pink Crystal Palace & Mirror's Edge cityscape!
    bm1, _ = compute_bone_matrices(r.model, rots, trans, make_root_mat(0.0, 0.90, 20.0, yaw_deg=180.0))
    t0 = time.time()
    img1 = r.render_frame((0.9, 2.20, 16.2), (0.0, 2.55, 30.0), 48.0, bm1, (0.0, 0.90, 20.0),
                          time_sec=5.0, beat_pulse=0.6, energy=0.85, blush_alpha=0.22, title_alpha=0.0)
    dt = time.time() - t0
    print(f"720p Full HDR+Shadow+4xMSAA+Bloom render time: {dt*1000:.1f} ms")
    Image.fromarray(img1).save(os.path.join(preview_dir, '01_royal_vista_and_pink_palace.png'))
    Image.fromarray(img1).save('.inspect/world_01_vista.jpg', quality=92)

    # 2. Aerial Establishing Shot + Title Card ("Ethereal Day") showing all 4 stage zones + skyline + Pink Palace
    bm2, _ = compute_bone_matrices(r.model, rots, trans, make_root_mat(0.0, 0.0, 0.0, yaw_deg=180.0))
    img2 = r.render_frame((-24.0, 18.5, -24.0), (2.0, 4.5, 22.0), 50.0, bm2, (0.0, 0.0, 0.0),
                          time_sec=4.0, beat_pulse=0.3, energy=0.6, title_alpha=0.95)
    Image.fromarray(img2).save(os.path.join(preview_dir, '02_cityscape_aerial_overview.png'))
    Image.fromarray(img2).save('.inspect/world_02_aerial.jpg', quality=92)

    # 3. Architectural Showcase of the Pink Crystal Palace (FF13/14 x Disney Pink)
    img3 = r.render_frame((-22.0, 42.0, 78.0), (0.0, 52.0, 248.0), 44.0, bm2, (0.0, 0.0, 0.0),
                          time_sec=12.0, beat_pulse=0.5, energy=0.7)
    Image.fromarray(img3).save(os.path.join(preview_dir, '03_pink_crystal_palace_closeup.png'))
    Image.fromarray(img3).save('.inspect/world_03_palace.jpg', quality=92)

    # 4. Crystal Garden Terrace & Central Prism Plaza with volumetric 3D-bent Sakura Trees + MEIKO closeup
    bm4, _ = compute_bone_matrices(r.model, rots, trans, make_root_mat(14.5, 0.36, 0.2, yaw_deg=-50.0))
    img4 = r.render_frame((11.6, 1.85, -2.5), (15.0, 1.55, 0.8), 44.0, bm4, (14.5, 0.36, 0.2),
                          time_sec=20.0, beat_pulse=0.4, energy=0.75, blush_alpha=0.25)
    Image.fromarray(img4).save(os.path.join(preview_dir, '04_crystal_garden_sakura_and_meiko.png'))
    Image.fromarray(img4).save('.inspect/world_04_garden.jpg', quality=92)
    # Warm-frame timing test (4x MSAA)
    t_w = time.time()
    for _ in range(5):
        r.render_frame((0.9, 2.20, 13.6), (0.0, 2.55, 28.0), 48.0, bm1, (0.0, 0.90, 17.5), time_sec=5.5, beat_pulse=0.5, energy=0.8)
    print(f"Warm 720p 4xMSAA avg: {(time.time() - t_w) / 5.0 * 1000:.1f} ms/frame")


if __name__ == '__main__':
    render_world_previews()
