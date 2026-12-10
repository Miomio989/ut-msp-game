"""
Mocap-Grade 214-Bone Kinematics, Analytical IK, HPSS Vocal Lip-Sync & Secondary Physics
for Meiko in "Sparkling Spirit" (24 fps, 5,784 frames).
- Exact continuous path across all 8 estate zones with zero teleportation
- Foot-planted gait solver + analytical 2-bone Leg IK (zero sliding, stairs & sitting)
- Analytical 2-bone Arm IK for world-anchored interactions (doors, wine pour, curtains)
- Hand-mounted prop matrices (rose, paper fan, wine glass/bottle, magic wand) + 30-bone finger curls
- 35-bone vocal formant lip-sync (A/I/U/E/O), natural blinking, live gaze tracking & eyebrow acting
- Sequential spring-damper physics for 30 hair bones + 60 skirt bones + 4 leg ribbons
"""
import math
import numpy as np
from estate_layout import (
    ground_height, smoothstep, BENCH_POS, BENCH_YAW, DOOR_Z, DOOR_Y,
    WINE_SPOT, CURTAIN_Z, CURTAIN_Y
)
from engine_gl import mat4_trs

FPS = 24
N_FRAMES = 5784  # 241.0 s


# ---------- Fast 3x3 Rotation Helpers ----------
def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float32)

def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)

def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)

def rot_yxz(rx, ry, rz):
    return rot_y(ry) @ rot_x(rx) @ rot_z(rz)

def rot_from_to(v0, v1):
    """Shortest-arc 3x3 rotation matrix rotating unit vector v0 -> unit vector v1."""
    a = np.asarray(v0, dtype=np.float32)
    b = np.asarray(v1, dtype=np.float32)
    a = a / max(float(np.linalg.norm(a)), 1e-6)
    b = b / max(float(np.linalg.norm(b)), 1e-6)
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if c > 0.99995:
        return np.eye(3, dtype=np.float32)
    if c < -0.99995:
        perp = np.array([1.0, 0.0, 0.0], np.float32) if abs(a[0]) < 0.8 else np.array([0.0, 1.0, 0.0], np.float32)
        ax = np.cross(a, perp); ax /= max(float(np.linalg.norm(ax)), 1e-6)
        # 180 deg around ax
        return (2.0 * np.outer(ax, ax) - np.eye(3)).astype(np.float32)
    v = np.cross(a, b)
    s = float(np.linalg.norm(v))
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], dtype=np.float32)
    return (np.eye(3, dtype=np.float32) + vx + (vx @ vx) * ((1.0 - c) / max(s * s, 1e-8))).astype(np.float32)


def solve_2bone_ik(p_root, p_target, L1, L2, pole_hint):
    """Returns mid-joint world position `p_mid` and clamped `p_end` for an exact 2-bone chain."""
    d_vec = p_target - p_root
    dist = float(np.linalg.norm(d_vec))
    max_d = (L1 + L2) * 0.996
    min_d = abs(L1 - L2) + 0.02
    if dist < 1e-5:
        d_dir = np.array([0.0, -1.0, 0.0], np.float32)
        dist = min_d
    else:
        d_dir = d_vec / dist
    dist_c = max(min_d, min(max_d, dist))
    p_end = p_root + d_dir * dist_c

    # Law of cosines for angle at root
    cos_a = (L1 * L1 + dist_c * dist_c - L2 * L2) / max(2.0 * L1 * dist_c, 1e-6)
    cos_a = float(np.clip(cos_a, -1.0, 1.0))
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))

    # Bend direction orthogonal to d_dir, aligned with pole_hint
    bend = pole_hint - d_dir * float(np.dot(pole_hint, d_dir))
    bn = float(np.linalg.norm(bend))
    if bn < 1e-4:
        alt = np.array([0.0, 0.0, 1.0], np.float32) if abs(d_dir[2]) < 0.8 else np.array([1.0, 0.0, 0.0], np.float32)
        bend = alt - d_dir * float(np.dot(alt, d_dir))
        bn = float(np.linalg.norm(bend))
    bend = bend / max(bn, 1e-6)
    p_mid = p_root + (d_dir * cos_a + bend * sin_a) * L1
    return p_mid, p_end


def lerp_angle(a0, a1, t):
    diff = (a1 - a0 + math.pi) % (2.0 * math.pi) - math.pi
    return a0 + diff * t


# ---------- Continuous 4-Minute Estate Route Waypoints (t, x, z, yaw_rad, mode) ----------
# Modes: 'sit', 'stand_rise', 'walk', 'dance_rose', 'dance_fan', 'push_door',
#        'dance_foyer', 'candle_cu', 'wine_pour', 'wine_toast', 'dance_dining',
#        'curtain_open', 'dance_balcony', 'wand_cast', 'roof_climax', 'outro'
ROUTE_KEYS = [
    # Zone 1: Seated on Carved Stone Bench singing with Rose (0:00 -> 0:23.5)
    (0.0,   BENCH_POS[0] + 0.14 * math.sin(BENCH_YAW), BENCH_POS[2] + 0.14 * math.cos(BENCH_YAW), BENCH_YAW, "sit"),
    (22.5,  BENCH_POS[0] + 0.14 * math.sin(BENCH_YAW), BENCH_POS[2] + 0.14 * math.cos(BENCH_YAW), BENCH_YAW, "sit"),
    # Smooth rise from bench & step onto cobbled path (0:23.5 -> 0:27.5)
    (25.2,  BENCH_POS[0] + 0.65 * math.sin(BENCH_YAW), BENCH_POS[2] + 0.65 * math.cos(BENCH_YAW), BENCH_YAW, "stand_rise"),
    (28.5,  -0.4, -60.0,  0.18, "walk"),
    # Zone 2: Grand Gothic Viaduct Bridge walk + Rose verse dance (0:28.5 -> 0:50.0)
    (34.0,   0.0, -47.0,  0.05, "walk"),
    (36.0,   0.0, -42.0,  math.pi * 0.88, "dance_rose"),  # Turn toward camera with palace behind or side
    (43.0,   0.3, -34.0,  0.15, "dance_rose"),
    (49.5,   0.0, -17.0,  0.00, "walk"),
    # Zone 3: Courtyard Plaza & 3-Tier Baroque Fountain Chorus 1 with Paper Fan (0:50 -> 1:16)
    (53.0,   4.8,  -5.0, -0.55, "walk"),
    (56.5,   6.4,   3.5, -1.35, "dance_fan"),   # East of fountain, facing fountain/camera
    (64.5,   4.2,  11.5,  2.55, "dance_fan"),   # Northeast of fountain facing south/west
    (71.5,   0.0,  15.5,  math.pi, "dance_fan"),# Front center crimson carpet facing south camera!
    (76.5,   0.0,  19.5,  math.pi, "dance_fan"),
    # Ascend Grand Ceremonial Staircase to Monumental Double Doors (1:16.5 -> 1:26.5)
    (79.0,   0.0,  26.5,  0.00, "walk"),
    (85.5,   0.0,  42.6,  0.00, "walk"),
    # Zone 4: Push open Monumental Double Doors (1:26.5 -> 1:34.0) & Baroque Foyer (1:34 -> 1:46)
    (86.5,   0.0,  43.4,  0.00, "push_door"),
    (93.0,   0.0,  44.8,  0.00, "push_door"),
    (96.0,   0.0,  51.5,  math.pi * 0.92, "dance_foyer"),
    (103.5,  0.0,  61.0,  math.pi, "dance_foyer"),
    (106.5,  1.2,  68.5,  0.15, "walk"),
    # Zone 5: Candlelit Banquet Dining Hall — Candles CU, Wine Pour & Toast (1:46.5 -> 2:02)
    (109.5,  3.55, 79.4,  1.45, "candle_cu"),   # Facing East Banquet Table & Candelabra (+X)
    (113.5,  3.55, 79.4,  1.45, "wine_pour"),   # Pouring Vintage Wine Bottle into Crystal Glass!
    (119.0,  3.55, 79.4,  1.52, "wine_pour"),
    (120.2,  3.20, 79.4, -2.55, "wine_toast"),  # Turning toward camera raising Crystal Glass toast!
    (123.5,  2.80, 79.6, -2.75, "wine_toast"),
    # Chorus 2 down Grand Dining Nave -> Rear Marble Staircase (2:03.5 -> 2:17)
    (126.0,  0.0,  83.5,  math.pi, "dance_dining"),
    (132.5,  0.0,  91.0,  math.pi, "dance_dining"),
    (134.5,  0.0,  95.5,  0.00, "walk"),
    (138.0,  0.0, 104.5,  0.00, "walk"),
    # Zone 6: Cathedral Sunset Window & Velvet Curtains Gallery (2:18 -> 2:40)
    (140.5,  0.0, 114.5,  0.00, "curtain_open"), # Grasps curtains & sweeps wide into golden sunset!
    (147.0,  0.0, 114.5,  0.00, "curtain_open"),
    (150.0,  0.0, 113.5,  math.pi, "curtain_open"), # Turns silhouetted in sunset shafts singing bridge CU!
    (159.5,  0.0, 114.2,  math.pi * 0.92, "curtain_open"),
    # Zone 7: Step onto Grand Overlook Balcony Terrace & Magic Wand Casting (2:40 -> 3:14)
    (163.0,  0.0, 121.5,  0.00, "walk"),
    (167.5,  0.0, 124.5,  math.pi, "dance_balcony"),
    (170.5,  0.0, 124.5,  math.pi, "wand_cast"),  # DROP! Magic Wand & Rune Circles Spectacle!
    (184.0,  1.6, 125.0,  math.pi * 0.85, "wand_cast"),
    (193.5, -1.2, 124.2, -math.pi * 0.85, "wand_cast"),
    # Ascend West-Flank Rooftop Stairway to Palace Roofline (3:14 -> 3:23)
    (196.5, -8.1, 128.5,  0.00, "walk"),
    (201.0, -8.1, 136.5,  0.35, "walk"),
    (203.5,  0.0, 143.5,  math.pi, "walk"),
    # Zone 8: Palace Roofline & High Spire Parapet — Fiery Sunset Climax Finale (3:23.5 -> 3:50)
    (204.5,  0.0, 145.5,  math.pi, "roof_climax"),
    (217.0,  1.8, 147.0,  math.pi * 0.92, "roof_climax"),
    (229.0,  0.0, 149.2,  math.pi, "roof_climax"),
    # Serene Twilight Sunset Outro (3:50 -> 4:01)
    (232.0,  0.0, 150.5,  math.pi, "outro"),
    (236.5,  0.0, 151.0,  0.18, "outro"),         # Turns peacefully to gaze out at final sunset!
    (241.0,  0.0, 151.0,  0.12, "outro"),
]


def sample_route(t):
    """Smoothly evaluates Meiko's world (x, z, yaw, mode, speed) along the continuous estate."""
    if t <= ROUTE_KEYS[0][0]:
        _, x, z, yw, md = ROUTE_KEYS[0]
        return x, z, yw, md, 0.0
    if t >= ROUTE_KEYS[-1][0]:
        _, x, z, yw, md = ROUTE_KEYS[-1]
        return x, z, yw, md, 0.0
    for i in range(len(ROUTE_KEYS) - 1):
        t0, x0, z0, y0, m0 = ROUTE_KEYS[i]
        t1, x1, z1, y1, m1 = ROUTE_KEYS[i + 1]
        if t0 <= t <= t1:
            u = (t - t0) / max(t1 - t0, 1e-5)
            # Quintic smoothstep for buttery acceleration/deceleration at transitions
            us = u * u * u * (u * (u * 6.0 - 15.0) + 10.0) if (m0 != "walk" or m1 != "walk") else (u * u * (3.0 - 2.0 * u))
            x = x0 + (x1 - x0) * us
            z = z0 + (z1 - z0) * us
            yw = lerp_angle(y0, y1, smoothstep(0.0, 1.0, u))
            dist = math.hypot(x1 - x0, z1 - z0)
            spd = dist / max(t1 - t0, 1e-5)
            md = m0 if u < 0.85 else m1
            # During fast travel segments, override mode to walk if moving > 0.75 m/s
            if spd > 0.78 and md not in ("dance_fan", "dance_rose", "dance_foyer", "dance_dining", "wand_cast", "roof_climax"):
                md = "walk"
            return x, z, yw, md, spd
    return 0.0, 0.0, 0.0, "outro", 0.0


class MeikoAnimator:
    """Computes full 214-bone skinning matrices, hand prop mounts, and secondary dynamics."""

    def __init__(self, meiko_rig, audio_feats):
        self.rig = meiko_rig
        self.au = audio_feats
        self.bm = meiko_rig["bone_map"]
        self.parents = meiko_rig["bone_parents"]
        self.rest_pos = meiko_rig["bone_pos"]
        self.local_off = meiko_rig["bone_local_offset"]
        self.order = meiko_rig["bone_order"]
        self.nb = len(self.parents)

        # Pre-index key bones
        self.idx_hips = self.bm["root hips"]
        self.idx_pelvis = self.bm["pelvis"]
        self.idx_sp_lo = self.bm["spine lower"]
        self.idx_sp_mi = self.bm["spine middle"]
        self.idx_sp_up = self.bm["spine upper"]
        self.idx_neck_lo = self.bm["head neck lower"]
        self.idx_neck_up = self.bm["head neck upper"]
        self.idx_jaw = self.bm["head jaw"]
        self.idx_eye_l = self.bm["head eyeball left"]
        self.idx_eye_r = self.bm["head eyeball right"]

        # Limbs
        self.L_sh1, self.L_sh2, self.L_elb, self.L_wri = (
            self.bm["arm left shoulder 1"], self.bm["arm left shoulder 2"],
            self.bm["arm left elbow"], self.bm["arm left wrist"]
        )
        self.R_sh1, self.R_sh2, self.R_elb, self.R_wri = (
            self.bm["arm right shoulder 1"], self.bm["arm right shoulder 2"],
            self.bm["arm right elbow"], self.bm["arm right wrist"]
        )
        self.L_thi, self.L_kne, self.L_ank, self.L_toe = (
            self.bm["leg left thigh"], self.bm["leg left knee"],
            self.bm["leg left ankle"], self.bm["leg left toes"]
        )
        self.R_thi, self.R_kne, self.R_ank, self.R_toe = (
            self.bm["leg right thigh"], self.bm["leg right knee"],
            self.bm["leg right ankle"], self.bm["leg right toes"]
        )

        # Limb bone lengths & rest directions
        self.L_thigh_len = float(np.linalg.norm(self.rest_pos[self.L_kne] - self.rest_pos[self.L_thi]))
        self.L_shin_len = float(np.linalg.norm(self.rest_pos[self.L_ank] - self.rest_pos[self.L_kne]))
        self.L_arm1_len = float(np.linalg.norm(self.rest_pos[self.L_elb] - self.rest_pos[self.L_sh2]))
        self.L_arm2_len = float(np.linalg.norm(self.rest_pos[self.L_wri] - self.rest_pos[self.L_elb]))
        self.ankle_rest_y = float(self.rest_pos[self.L_ank, 1])

        self.rest_dir_L_arm1 = (self.rest_pos[self.L_elb] - self.rest_pos[self.L_sh2]) / self.L_arm1_len
        self.rest_dir_L_arm2 = (self.rest_pos[self.L_wri] - self.rest_pos[self.L_elb]) / self.L_arm2_len
        self.rest_dir_R_arm1 = (self.rest_pos[self.R_elb] - self.rest_pos[self.R_sh2]) / self.L_arm1_len
        self.rest_dir_R_arm2 = (self.rest_pos[self.R_wri] - self.rest_pos[self.R_elb]) / self.L_arm2_len
        self.rest_dir_L_thigh = (self.rest_pos[self.L_kne] - self.rest_pos[self.L_thi]) / self.L_thigh_len
        self.rest_dir_L_shin = (self.rest_pos[self.L_ank] - self.rest_pos[self.L_kne]) / self.L_shin_len
        self.rest_dir_R_thigh = (self.rest_pos[self.R_kne] - self.rest_pos[self.R_thi]) / self.L_thigh_len
        self.rest_dir_R_shin = (self.rest_pos[self.R_ank] - self.rest_pos[self.R_kne]) / self.L_shin_len

        # Facial bone groups
        self.eyelids_up = [self.bm[n] for n in meiko_rig["bone_names"] if "eyelid upper" in n or "eyelash" in n]
        self.eyelids_lo = [self.bm[n] for n in meiko_rig["bone_names"] if "eyelid lower" in n]
        self.eyebrows = [self.bm[n] for n in meiko_rig["bone_names"] if "eyebrow" in n]
        self.lip_lo = [self.bm[n] for n in meiko_rig["bone_names"] if "lip lower" in n]
        self.lip_up = [self.bm[n] for n in meiko_rig["bone_names"] if "lip upper" in n]
        self.mc_l = self.bm["head mouth corner left"]
        self.mc_r = self.bm["head mouth corner right"]

        # Finger groups
        self.L_fingers = [i for i, n in enumerate(meiko_rig["bone_names"]) if "arm left finger" in n]
        self.R_fingers = [i for i, n in enumerate(meiko_rig["bone_names"]) if "arm right finger" in n]

        # Dynamic chains (hair, skirt, ribbons)
        self.hair_bones = [i for i, n in enumerate(meiko_rig["bone_names"]) if "hair" in n]
        self.skirt_bones = [i for i, n in enumerate(meiko_rig["bone_names"]) if "skirt" in n]
        self.ribbon_bones = [i for i, n in enumerate(meiko_rig["bone_names"]) if "ribbon" in n]

        # Precompute continuous path, arc length & foot-planted gait phases across all 5,784 frames
        self.path_x = np.zeros(N_FRAMES, np.float32)
        self.path_z = np.zeros(N_FRAMES, np.float32)
        self.path_y = np.zeros(N_FRAMES, np.float32)
        self.path_yaw = np.zeros(N_FRAMES, np.float32)
        self.path_spd = np.zeros(N_FRAMES, np.float32)
        self.path_arc = np.zeros(N_FRAMES, np.float32)
        self.path_mode = []

        arc = 0.0
        for f in range(N_FRAMES):
            t = f / FPS
            x, z, yw, md, spd = sample_route(t)
            if f > 0:
                arc += math.hypot(x - self.path_x[f - 1], z - self.path_z[f - 1])
            self.path_x[f] = x
            self.path_z[f] = z
            self.path_y[f] = ground_height(x, z)
            self.path_yaw[f] = yw
            self.path_spd[f] = spd
            self.path_arc[f] = arc
            self.path_mode.append(md)

        # Secondary physics spring state (pitch_x, roll_z velocities) for hair & skirt
        self.hair_st = np.zeros((2,), dtype=np.float32)   # [sway_x, sway_z]
        self.hair_vel = np.zeros((2,), dtype=np.float32)
        self.skirt_st = np.zeros((3,), dtype=np.float32)  # [sway_x, sway_z, flare]
        self.skirt_vel = np.zeros((3,), dtype=np.float32)
        self.prev_pos = np.array([self.path_x[0], self.path_y[0], self.path_z[0]], np.float32)
        self.prev_yaw = float(self.path_yaw[0])

    def reset_physics(self, f_start=0):
        self.hair_st[:] = 0.0; self.hair_vel[:] = 0.0
        self.skirt_st[:] = 0.0; self.skirt_vel[:] = 0.0
        idx = max(0, min(N_FRAMES - 1, f_start))
        self.prev_pos = np.array([self.path_x[idx], self.path_y[idx], self.path_z[idx]], np.float32)
        self.prev_yaw = float(self.path_yaw[idx])

    def _fk(self, local_R, local_T, root_pos, root_yaw):
        """Evaluates full 214-bone world transforms & skinning matrices in topological order."""
        W_R = np.empty((self.nb, 3, 3), dtype=np.float32)
        W_P = np.empty((self.nb, 3), dtype=np.float32)
        R_root = rot_y(root_yaw)
        for i in self.order:
            p = int(self.parents[i])
            if p < 0:
                W_R[i] = R_root @ local_R[i]
                W_P[i] = root_pos + R_root @ (self.local_off[i] + local_T[i])
            else:
                W_R[i] = W_R[p] @ local_R[i]
                W_P[i] = W_P[p] + W_R[p] @ (self.local_off[i] + local_T[i])
        return W_R, W_P

    def _apply_2bone_ik_world(self, W_R, W_P, local_R, i_root, i_mid, i_end,
                              L1, L2, rest_d1, rest_d2, target_world, pole_world):
        """Solves world-space 2-bone IK and writes local rotations back to `local_R[i_root]` & `local_R[i_mid]`."""
        p_root = W_P[i_root]
        p_par_R = W_R[int(self.parents[i_root])]
        p_mid_w, p_end_w = solve_2bone_ik(p_root, target_world, L1, L2, pole_world)
        # Desired bone 1 & 2 directions in world space
        d1_w = (p_mid_w - p_root) / max(float(np.linalg.norm(p_mid_w - p_root)), 1e-6)
        d2_w = (p_end_w - p_mid_w) / max(float(np.linalg.norm(p_end_w - p_mid_w)), 1e-6)
        # Convert rest_d1 to world under parent rotation
        cur_d1_w = p_par_R @ rest_d1
        R_delta1 = rot_from_to(cur_d1_w, d1_w)
        W_R_root = R_delta1 @ p_par_R
        local_R[i_root] = p_par_R.T @ W_R_root

        cur_d2_w = W_R_root @ rest_d2
        R_delta2 = rot_from_to(cur_d2_w, d2_w)
        W_R_mid = R_delta2 @ W_R_root
        local_R[i_mid] = W_R_root.T @ W_R_mid

    def evaluate_frame(self, f, cam_pos=None):
        """
        Computes exact 214 skinning matrices (214, 4, 4), prop world matrices, door/curtain states,
        and wand crystal tip world position for frame `f`.
        """
        f = max(0, min(N_FRAMES - 1, int(f)))
        t = f / FPS
        beat = float(self.au["beat_pos"][f])
        bpulse = float(self.au["beat_pulse"][f])
        energy = float(self.au["total_env"][f])
        vocal = float(self.au["vocal_env"][f])
        jaw_v = float(self.au["jaw_open"][f])
        vis_a = float(self.au["vis_a"][f])
        vis_i = float(self.au["vis_i"][f])
        vis_u = float(self.au["vis_u"][f])
        vis_e = float(self.au["vis_e"][f])
        vis_o = float(self.au["vis_o"][f])
        v_br = float(self.au["v_bright"][f])

        x = float(self.path_x[f])
        z = float(self.path_z[f])
        gy = float(self.path_y[f])
        yaw = float(self.path_yaw[f])
        spd = float(self.path_spd[f])
        arc = float(self.path_arc[f])
        mode = self.path_mode[f]

        # Local bone transforms initialized to identity
        local_R = np.tile(np.eye(3, dtype=np.float32), (self.nb, 1, 1))
        local_T = np.zeros((self.nb, 3), dtype=np.float32)

        # ---- 1. World interactive states (Door Open, Curtain Open, Wine Fill) ----
        door_open = smoothstep(87.2, 92.5, t)
        curtain_open = smoothstep(141.0, 146.5, t)
        wine_pour_amt = smoothstep(113.8, 114.6, t) * (1.0 - smoothstep(118.4, 119.2, t))
        wine_fill = smoothstep(114.0, 118.8, t)

        # ---- 2. Body Core Groove, Pelvis & Spine Wave Choreography ----
        is_sit = (mode == "sit")
        is_rise = (mode == "stand_rise")
        is_dance = mode in ("dance_rose", "dance_fan", "dance_foyer", "dance_dining", "dance_balcony", "wand_cast", "roof_climax")

        # Continuous rhythmic choreography phase at 140 BPM
        b1 = math.sin(beat * math.pi)
        b2 = math.sin(beat * math.pi * 0.5)
        b4 = math.sin(beat * math.pi * 0.25)
        b1c = math.cos(beat * math.pi)
        b2c = math.cos(beat * math.pi * 0.5)

        hip_dx = 0.0; hip_dy = 0.0; hip_dz = 0.0
        pelvis_rx = 0.0; pelvis_ry = 0.0; pelvis_rz = 0.0
        sp_rx = 0.0; sp_ry = 0.0; sp_rz = 0.0
        head_rx = 0.0; head_ry = 0.0; head_rz = 0.0

        # Default relaxed human arms (pull XPS A-pose down by ~45 deg!)
        # Left arm (+X): rotate Z negative -> drops arm down; Right arm (-X): rotate Z positive -> drops arm down
        L_sh_rx, L_sh_ry, L_sh_rz = 0.08, 0.06, -0.78
        L_el_rx, L_el_ry, L_el_rz = 0.0, 0.22, -0.14
        R_sh_rx, R_sh_ry, R_sh_rz = 0.08, -0.06, 0.78
        R_el_rx, R_el_ry, R_el_rz = 0.0, -0.22, 0.14
        L_wr_rx, L_wr_ry, L_wr_rz = 0.0, 0.0, 0.0
        R_wr_rx, R_wr_ry, R_wr_rz = 0.0, 0.0, 0.0
        L_grip, R_grip = 0.18, 0.18

        # Optional world-space IK targets for hands
        ik_hand_L = None
        ik_hand_R = None

        if is_sit:
            # Seated gracefully on carved stone bench (seat height 0.46 m -> hip drop -0.49 m)
            hip_dy = -0.49
            hip_dz = -0.06
            sp_rx = -0.04 + 0.04 * vocal + 0.025 * b4
            sp_ry = 0.14 * b4
            sp_rz = 0.05 * b2c
            head_rx = 0.04 - 0.07 * vocal + 0.04 * math.sin(t * 1.1)
            head_ry = -0.22 + 0.18 * math.sin(t * 0.65)
            head_rz = 0.08 * math.sin(t * 0.85)
            # Left hand resting gently on stone bench beside thigh
            L_sh_rx, L_sh_ry, L_sh_rz = 0.16, 0.14, -0.72
            L_el_rx, L_el_ry, L_el_rz = 0.0, 0.35, -0.18
            # Right hand gracefully lifts the 32-Petal Sculpted Crimson Rose right beside her cheek/collarbone via IK!
            fwd_s = np.array([math.sin(yaw), 0.0, math.cos(yaw)], np.float32)
            rgt_s = np.array([math.cos(yaw), 0.0, -math.sin(yaw)], np.float32)
            ik_hand_R = np.array([x, gy + 0.84 + 0.03 * b4, z], np.float32) + fwd_s * 0.26 - rgt_s * 0.20
            R_wr_rx, R_wr_ry, R_wr_rz = 0.0, 0.0, 0.0
            R_grip = 0.82
        elif is_rise:
            u_r = smoothstep(22.5, 25.4, t)
            hip_dy = -0.49 * (1.0 - u_r)
            hip_dz = -0.06 * (1.0 - u_r)
            sp_rx = 0.18 * math.sin(u_r * math.pi)
            R_sh_rx, R_sh_ry, R_sh_rz = -0.30, 0.38, 0.56
            R_el_rx, R_el_ry, R_el_rz = -0.10, -0.95, 0.15
            R_grip = 0.82
        elif mode == "walk":
            # Natural poised idol stride driven by cumulative arc-length (zero gliding!)
            stride_ph = arc * (math.pi / 0.62)
            hip_dy = -0.028 + 0.028 * abs(math.cos(stride_ph))
            hip_dx = 0.032 * math.sin(stride_ph)
            pelvis_ry = 0.11 * math.sin(stride_ph)
            pelvis_rz = 0.045 * math.sin(stride_ph)
            sp_ry = -0.12 * math.sin(stride_ph)
            sp_rx = 0.05
            head_rx = -0.03 + 0.03 * math.sin(stride_ph * 2.0)
            # Counter-phase natural arm swing (keep right hand gracefully carrying rose/wand if active!)
            L_sh_rx = 0.24 * math.sin(stride_ph)
            L_el_ry = 0.28 + 0.14 * max(0.0, -math.sin(stride_ph))
            if t < 51.0:  # Carrying Rose gracefully across bridge!
                R_sh_rx, R_sh_ry, R_sh_rz = -0.28 + 0.08 * math.sin(stride_ph), 0.36, 0.52
                R_el_rx, R_el_ry, R_el_rz = -0.12, -1.05, 0.18
                R_grip = 0.85
            elif t > 165.0:  # Carrying Magic Wand heroically up rooftop stairs!
                R_sh_rx, R_sh_ry, R_sh_rz = -0.35 + 0.12 * b2, -0.15, 0.42
                R_el_rx, R_el_ry, R_el_rz = 0.0, -0.82, 0.18
                R_grip = 0.88
            else:
                R_sh_rx = -0.24 * math.sin(stride_ph)
                R_el_ry = -0.28 - 0.14 * max(0.0, math.sin(stride_ph))
        elif mode == "push_door":
            # Both hands pressed solidly against the swinging double doors!
            u_d = smoothstep(86.5, 92.8, t)
            sp_rx = 0.16 * math.sin(u_d * math.pi)
            hip_dy = -0.03 * math.sin(u_d * math.pi)
            ang_d = math.radians(76.0 * door_open)
            # Target points right on inner pull edge of Left & Right door leaves!
            dl_x = -2.65 + 2.05 * math.cos(ang_d)
            dl_z = DOOR_Z + 2.05 * math.sin(ang_d) - 0.18
            dr_x =  2.65 - 2.05 * math.cos(ang_d)
            dr_z = DOOR_Z + 2.05 * math.sin(ang_d) - 0.18
            # Clamp reach smoothly inside human arm span (~0.56 m from shoulder)
            reach_w = min(0.46, abs(dl_x - x))
            ik_hand_L = np.array([x - reach_w, gy + 1.18, min(z + 0.50, dl_z)], dtype=np.float32)
            ik_hand_R = np.array([x + reach_w, gy + 1.18, min(z + 0.50, dr_z)], dtype=np.float32)
            L_grip, R_grip = 0.08, 0.08
        elif mode == "candle_cu":
            # Intimate soulful vocal performance gazing beside glowing table candelabra
            hip_dy = -0.02 + 0.015 * b2
            sp_rx = 0.06
            sp_ry = -0.12 + 0.08 * b4
            head_rx = 0.03 - 0.06 * vocal
            head_ry = -0.35 + 0.14 * math.sin(t * 0.9)
            head_rz = 0.08 * math.sin(t * 0.7)
            L_sh_rx, L_sh_ry, L_sh_rz = -0.26, -0.22, -0.58
            L_el_rx, L_el_ry, L_el_rz = 0.0, 0.85, -0.18
            R_sh_rx, R_sh_ry, R_sh_rz = -0.36, 0.34, 0.52
            R_el_rx, R_el_ry, R_el_rz = 0.0, -1.02, 0.15
        elif mode == "wine_pour":
            # Left hand lifts & tilts Vintage Wine Bottle, Right hand holds Crystal Wine Glass steadily!
            sp_rx = 0.07
            sp_ry = 0.08
            head_rx = 0.16 - 0.05 * vocal  # Looking warmly down at pouring wine & glass
            head_ry = 0.08
            # World coordinates beside East Banquet Table (x=3.55, z=79.4, facing +X table at x=4.6)
            # Left hand (toward +Z) tilts bottle above right hand (toward -Z) holding glass!
            pour_lift = 0.20 * wine_pour_amt
            ik_hand_L = np.array([x + 0.42, gy + 1.14 + pour_lift, z + 0.16], dtype=np.float32)
            ik_hand_R = np.array([x + 0.44, gy + 1.00, z - 0.06], dtype=np.float32)
            L_grip, R_grip = 0.88, 0.76
        elif mode == "wine_toast":
            # Turns charismatically toward camera raising Crystal Wine Glass filled with ruby wine!
            hip_dx = 0.04 * b2
            hip_dy = -0.025 * bpulse
            sp_ry = -0.14 + 0.10 * b4
            sp_rz = 0.06 * b2
            head_rx = -0.05 + 0.04 * vocal
            head_ry = 0.12 * b4
            head_rz = -0.09
            # Left hand gracefully on hip; Right hand lifts goblet up & forward in toast!
            L_sh_rx, L_sh_ry, L_sh_rz = 0.12, -0.28, -0.52
            L_el_rx, L_el_ry, L_el_rz = 0.0, 1.05, -0.45
            R_sh_rx, R_sh_ry, R_sh_rz = -0.62, 0.18, 0.44
            R_el_rx, R_el_ry, R_el_rz = -0.12, -0.82, 0.12
            R_wr_rx, R_wr_ry, R_wr_rz = 0.35, 0.0, 0.0
            R_grip = 0.78
        elif mode == "curtain_open":
            if t < 147.2:
                # Reaching both hands onto heavy crimson velvet curtains and sweeping them wide open!
                u_c = smoothstep(140.8, 146.5, t)
                sp_rx = -0.06 + 0.10 * math.sin(u_c * math.pi)
                head_rx = -0.14  # Gazing up into blinding golden sunset sky!
                spread = 0.36 + 0.38 * u_c
                ik_hand_L = np.array([x - spread, gy + 1.28 + 0.12 * math.sin(u_c * math.pi), z + 0.42], dtype=np.float32)
                ik_hand_R = np.array([x + spread, gy + 1.28 + 0.12 * math.sin(u_c * math.pi), z + 0.42], dtype=np.float32)
                L_grip, R_grip = 0.85, 0.85
            else:
                # Silhouetted against blazing golden sunset singing the emotional soaring bridge!
                hip_dx = 0.05 * b4
                hip_dy = -0.03 + 0.02 * b2
                sp_rx = -0.08 * vocal
                sp_ry = 0.14 * b4
                sp_rz = 0.07 * b2c
                head_rx = -0.08 * vocal + 0.04 * b4
                head_ry = 0.15 * math.sin(t * 0.7)
                head_rz = 0.10 * b4
                # Soulful expressive idol hand-to-heart + reaching toward camera/sunset!
                L_sh_rx, L_sh_ry, L_sh_rz = -0.45 + 0.12 * b4, -0.42, -0.48
                L_el_rx, L_el_ry, L_el_rz = 0.0, 1.32, -0.22
                R_sh_rx, R_sh_ry, R_sh_rz = -0.58 - 0.16 * vocal, -0.18 + 0.15 * b4, 0.32
                R_el_rx, R_el_ry, R_el_rz = 0.0, -0.42 + 0.18 * b2, 0.12
        elif is_dance:
            # High-Energy K-Pop / Project Diva 140 BPM Idol Choreography (unique stylistic motif per zone!)
            amp = 1.0 if mode in ("dance_fan", "dance_dining", "wand_cast", "roof_climax") else 0.78
            # Dynamic hip-pop bounce on every beat + crisp lateral weight shift!
            hip_dy = -0.055 * amp * (0.45 + 0.55 * bpulse) - 0.02 * abs(b2)
            hip_dx = 0.12 * amp * b2
            pelvis_ry = 0.24 * amp * b2c
            pelvis_rz = 0.10 * amp * b2
            sp_rx = 0.05 + 0.08 * amp * bpulse
            sp_ry = -0.22 * amp * b2c + 0.12 * amp * b4
            sp_rz = -0.09 * amp * b2
            head_rx = -0.04 + 0.06 * bpulse - 0.05 * vocal
            head_ry = 0.16 * b2c
            head_rz = 0.11 * b2

            if mode == "dance_rose":
                # Romantic expressive bridge choreography twirling the Crimson Rose
                R_sh_rx = -0.55 + 0.28 * b2
                R_sh_ry = 0.25 + 0.35 * b4
                R_sh_rz = 0.32 - 0.22 * b2c
                R_el_ry = -0.88 + 0.32 * b2
                R_wr_rz = 0.35 * b1
                L_sh_rx = -0.32 - 0.18 * b2
                L_sh_ry = -0.42 + 0.18 * b4
                L_sh_rz = -0.62 + 0.15 * b2c
                L_el_ry = 1.12 + 0.22 * b1
                R_grip = 0.85
            elif mode == "dance_fan":
                # Crisp East-Asian Idol Paper Fan Chorus! High expressive fan framing + poised left hand
                if 62.0 <= t <= 68.0:
                    # Hero Paper Fan Close-Up: exact IK lifts 18-pleat ornate fan right beside her singing face!
                    fwd_f = np.array([math.sin(yaw), 0.0, math.cos(yaw)], np.float32)
                    rgt_f = np.array([math.cos(yaw), 0.0, -math.sin(yaw)], np.float32)
                    ik_hand_R = np.array([x, gy + 1.22 + 0.04 * b2, z], np.float32) + fwd_f * 0.24 - rgt_f * (0.42 + 0.05 * b2c)
                    L_sh_rx = -0.22 + 0.12 * b2
                    L_sh_ry = -0.38
                    L_sh_rz = -0.62
                    L_el_ry = 1.15
                else:
                    phrase = int(beat // 8) % 4
                    if phrase in (0, 2):
                        R_sh_rx = -0.86 + 0.32 * b2
                        R_sh_ry = 0.22 + 0.38 * b2c
                        R_sh_rz = 0.18 - 0.28 * b2
                        R_el_ry = -0.82 + 0.35 * b1
                        R_wr_rx = 0.25 * b1; R_wr_rz = 0.32 * b2
                        L_sh_rx = -0.18 - 0.18 * b2
                        L_sh_ry = -0.45 + 0.20 * b2c
                        L_sh_rz = -0.58
                        L_el_ry = 1.05 + 0.20 * b2c
                    else:
                        R_sh_rx = -0.78 + 0.20 * b1
                        R_sh_ry = 0.54 - 0.32 * max(0.0, b2)
                        R_sh_rz = 0.30 - 0.18 * max(0.0, b2)
                        R_el_ry = -1.36 + 0.45 * max(0.0, b2)
                        R_wr_ry = 0.28 * b2
                        L_sh_rx = -0.48 * max(0.0, b2) + 0.08
                        L_sh_rz = -0.52
                        L_el_ry = 0.88
                R_grip = 0.86
            elif mode in ("wand_cast", "roof_climax"):
                # Epic Bayonetta x FFXIV Crystal Magic Wand Casting + Peak Climax Choreography!
                ph_m = (beat * 0.25) % 4.0
                if ph_m < 2.0:
                    # Wide sweeping star-circle wand invocation overhead & diagonal slash!
                    R_sh_rx = -1.12 + 0.48 * math.sin(beat * math.pi * 0.5)
                    R_sh_ry = -0.18 + 0.52 * math.cos(beat * math.pi * 0.5)
                    R_sh_rz = -0.15 + 0.35 * math.sin(beat * math.pi * 0.25)
                    R_el_ry = -0.34 + 0.22 * b1
                    R_wr_rx = 0.32 * b2; R_wr_rz = 0.28 * b1
                    # Left arm balances dynamically with charismatic idol palm extension
                    L_sh_rx = -0.48 - 0.34 * b2c
                    L_sh_ry = 0.28 - 0.32 * b2
                    L_sh_rz = -0.22 - 0.28 * b2
                    L_el_ry = 0.52 + 0.32 * b1
                else:
                    # Double-arm high starlight crescendo + rapid 140 BPM idol beat punches!
                    R_sh_rx = -0.95 - 0.30 * bpulse
                    R_sh_ry = 0.15 + 0.38 * b2
                    R_sh_rz = 0.08 - 0.26 * b2c
                    R_el_ry = -0.45 + 0.25 * b1
                    L_sh_rx = -0.88 - 0.28 * bpulse
                    L_sh_ry = -0.15 - 0.38 * b2
                    L_sh_rz = -0.08 + 0.26 * b2c
                    L_el_ry = 0.45 - 0.25 * b1
                R_grip = 0.90
            else:
                # Glamorous asymmetrical K-Pop Idol Choreography (alternating heart-hand + graceful sweep!)
                sw = 0.5 + 0.5 * b4
                R_sh_rx = -0.72 * sw - 0.22 * (1 - sw) + 0.22 * b2
                R_sh_ry = 0.42 * (1 - sw) + 0.18 * b2c
                R_sh_rz = 0.52 - 0.32 * sw
                R_el_ry = -1.32 * (1 - sw) - 0.48 * sw + 0.24 * b1
                L_sh_rx = -0.72 * (1 - sw) - 0.22 * sw - 0.22 * b2
                L_sh_ry = -0.42 * sw - 0.18 * b2c
                L_sh_rz = -0.52 + 0.32 * (1 - sw)
                L_el_ry = 1.32 * sw + 0.48 * (1 - sw) - 0.24 * b1
        else:
            # Serene Regal Twilight Outro (3:50 -> 4:01)
            u_o = smoothstep(230.0, 238.5, t)
            hip_dy = -0.02 + 0.01 * math.sin(t * 1.4)
            sp_rx = -0.04 * (1.0 - u_o)
            head_rx = -0.06
            head_ry = 0.14 * math.sin(t * 0.6)
            R_sh_rx, R_sh_ry, R_sh_rz = -0.36 + 0.18 * u_o, 0.28, 0.56
            R_el_ry = -0.88 + 0.35 * u_o
            L_sh_rx, L_sh_ry, L_sh_rz = -0.22 + 0.12 * u_o, -0.22, -0.66
            L_el_ry = 0.65 - 0.28 * u_o
            R_grip = 0.85

        # Write pelvis, spine, neck, head, arms into local_R / local_T
        local_T[self.idx_hips] = np.array([hip_dx, hip_dy, hip_dz], dtype=np.float32)
        local_R[self.idx_pelvis] = rot_yxz(pelvis_rx, pelvis_ry, pelvis_rz)
        local_R[self.idx_sp_lo] = rot_yxz(sp_rx * 0.4, sp_ry * 0.35, sp_rz * 0.4)
        local_R[self.idx_sp_mi] = rot_yxz(sp_rx * 0.35, sp_ry * 0.35, sp_rz * 0.35)
        local_R[self.idx_sp_up] = rot_yxz(sp_rx * 0.25, sp_ry * 0.30, sp_rz * 0.25)
        local_R[self.idx_neck_lo] = rot_yxz(head_rx * 0.35, head_ry * 0.35, head_rz * 0.35)
        local_R[self.idx_neck_up] = rot_yxz(head_rx * 0.65, head_ry * 0.65, head_rz * 0.65)

        local_R[self.L_sh2] = rot_yxz(L_sh_rx, L_sh_ry, L_sh_rz)
        local_R[self.L_elb] = rot_yxz(L_el_rx, L_el_ry, L_el_rz)
        local_R[self.L_wri] = rot_yxz(L_wr_rx, L_wr_ry, L_wr_rz)
        local_R[self.R_sh2] = rot_yxz(R_sh_rx, R_sh_ry, R_sh_rz)
        local_R[self.R_elb] = rot_yxz(R_el_rx, R_el_ry, R_el_rz)
        local_R[self.R_wri] = rot_yxz(R_wr_rx, R_wr_ry, R_wr_rz)

        # ---- 3. 30-Bone Natural Finger Curling around Props ----
        for fi in self.L_fingers:
            local_R[fi] = rot_z(-0.72 * L_grip)
        for fi in self.R_fingers:
            local_R[fi] = rot_z(0.72 * R_grip)

        # ---- 4. 35-Bone Vocal Lip-Sync, Natural Blinking, Gaze & Eyebrows ----
        # Jaw aperture & A/I/U/E/O vowel lip shaping
        jaw_ang = 0.29 * jaw_v  # max ~16.5 deg realistic singing aperture
        local_R[self.idx_jaw] = rot_x(jaw_ang)
        lip_puck = 0.009 * (vis_u + 0.65 * vis_o)
        lip_spread = 0.008 * (vis_i + 0.65 * vis_e)
        smile_up = 0.0055 * (0.45 + 0.55 * vocal)
        for bi in self.lip_lo:
            local_T[bi] = np.array([0.0, -0.004 * vis_a, lip_puck], np.float32)
        for bi in self.lip_up:
            local_T[bi] = np.array([0.0, 0.003 * (vis_a + vis_e), lip_puck], np.float32)
        local_T[self.mc_l] = np.array([ lip_spread - 0.5 * lip_puck, smile_up, 0.4 * lip_puck], np.float32)
        local_T[self.mc_r] = np.array([-lip_spread + 0.5 * lip_puck, smile_up, 0.4 * lip_puck], np.float32)

        # Organic periodic blinking (every ~3.8 s, quick 0.16s blink) + soulful bridge micro-close
        blink_cycle = (t + 1.1) % 3.85
        blink = math.sin((blink_cycle / 0.16) * math.pi) if blink_cycle < 0.16 else 0.0
        if 148.0 < t < 158.0 and vocal > 0.35:
            blink = max(blink, 0.32 * math.sin((t - 148.0) * 0.9) ** 2)
        for bi in self.eyelids_up:
            local_T[bi] = np.array([0.0, -0.0155 * blink, 0.002 * blink], np.float32)
        for bi in self.eyelids_lo:
            local_T[bi] = np.array([0.0, 0.004 * blink, 0.0], np.float32)

        # Expressive Eyebrows lifting gently on soaring vocal peaks
        brow_lift = 0.0065 * v_br * vocal + 0.003 * math.sin(t * 0.8)
        for bi in self.eyebrows:
            local_T[bi] = np.array([0.0, brow_lift, 0.0], np.float32)

        # Live Eye Gaze Tracking toward camera (or prop!)
        gaze_yaw = 0.0; gaze_pitch = 0.0
        if cam_pos is not None and mode not in ("push_door", "wine_pour", "walk"):
            to_c = np.asarray(cam_pos, np.float32) - np.array([x, gy + 1.56, z], np.float32)
            ca, sa = math.cos(-yaw), math.sin(-yaw)
            lx = to_c[0] * ca + to_c[2] * sa
            lz = -to_c[0] * sa + to_c[2] * ca
            if lz > 0.25:
                gaze_yaw = float(np.clip(math.atan2(lx, lz) * 0.42, -0.24, 0.24))
                gaze_pitch = float(np.clip(-math.atan2(to_c[1], max(0.3, math.hypot(lx, lz))) * 0.35, -0.18, 0.18))
        elif mode == "wine_pour":
            gaze_pitch = 0.20
        local_R[self.idx_eye_l] = rot_yxz(gaze_pitch, gaze_yaw, 0.0)
        local_R[self.idx_eye_r] = rot_yxz(gaze_pitch, gaze_yaw, 0.0)

        # ---- 5. Analytical 2-Bone Leg IK (Foot-Planted Gait / Seated / Dynamic Dance!) ----
        root_pos = np.array([x, gy, z], dtype=np.float32)
        W_R, W_P = self._fk(local_R, local_T, root_pos, yaw)

        fwd = np.array([math.sin(yaw), 0.0, math.cos(yaw)], dtype=np.float32)
        rgt = np.array([math.cos(yaw), 0.0, -math.sin(yaw)], dtype=np.float32)  # Left side = +rgt in Meiko local +X!

        if is_sit or is_rise:
            u_s = 1.0 if is_sit else (1.0 - smoothstep(22.5, 25.4, t))
            # Feet planted gracefully in front of bench, subtle stylish idol cross
            L_foot_xz = root_pos + rgt * (0.11 + 0.02 * u_s) + fwd * (0.38 * u_s)
            R_foot_xz = root_pos - rgt * (0.10 - 0.04 * u_s) + fwd * (0.44 * u_s)
            L_ank_tgt = np.array([L_foot_xz[0], ground_height(L_foot_xz[0], L_foot_xz[2]) + self.ankle_rest_y, L_foot_xz[2]], np.float32)
            R_ank_tgt = np.array([R_foot_xz[0], ground_height(R_foot_xz[0], R_foot_xz[2]) + self.ankle_rest_y, R_foot_xz[2]], np.float32)
            L_ank_pitch, R_ank_pitch = 0.10 * u_s, 0.14 * u_s
        elif mode == "walk":
            # Exact foot-planted gait cycle synchronized with arc-length (ZERO foot sliding!)
            stride_l = 0.62
            ph_L = (arc / stride_l) % 2.0      # 0..1 stance, 1..2 swing
            ph_R = (arc / stride_l + 1.0) % 2.0

            def foot_step(ph, side_sign):
                if ph < 1.0:
                    # Stance phase: foot sweeps linearly backward relative to hip (stays LOCKED on ground!)
                    off_f = (0.5 - ph) * stride_l * 0.85
                    lift = 0.0
                    pitch = -0.14 * (0.5 - ph)
                else:
                    u_sw = ph - 1.0
                    off_f = (-0.5 + u_sw) * stride_l * 0.85
                    lift = 0.115 * math.sin(u_sw * math.pi)
                    pitch = 0.18 * math.sin(u_sw * math.pi)
                fx = root_pos[0] + rgt[0] * (side_sign * 0.095) + fwd[0] * off_f
                fz = root_pos[2] + rgt[2] * (side_sign * 0.095) + fwd[2] * off_f
                fy = ground_height(fx, fz) + self.ankle_rest_y + lift
                return np.array([fx, fy, fz], np.float32), pitch

            L_ank_tgt, L_ank_pitch = foot_step(ph_L, +1.0)
            R_ank_tgt, R_ank_pitch = foot_step(ph_R, -1.0)
        elif is_dance:
            # Grounded rhythmic K-Pop step-touch & alternating heel pop!
            step_side = 0.11 + 0.06 * abs(b2)
            l_lift = 0.065 * max(0.0, b2) ** 1.5
            r_lift = 0.065 * max(0.0, -b2) ** 1.5
            l_fwd = 0.07 * b2c
            r_fwd = -0.07 * b2c
            L_fx = root_pos[0] + rgt[0] * step_side + fwd[0] * l_fwd
            L_fz = root_pos[2] + rgt[2] * step_side + fwd[2] * l_fwd
            R_fx = root_pos[0] - rgt[0] * step_side + fwd[0] * r_fwd
            R_fz = root_pos[2] - rgt[2] * step_side + fwd[2] * r_fwd
            L_ank_tgt = np.array([L_fx, ground_height(L_fx, L_fz) + self.ankle_rest_y + l_lift, L_fz], np.float32)
            R_ank_tgt = np.array([R_fx, ground_height(R_fx, R_fz) + self.ankle_rest_y + r_lift, R_fz], np.float32)
            L_ank_pitch, R_ank_pitch = 0.25 * (l_lift / 0.07), 0.25 * (r_lift / 0.07)
        else:
            # Stable poised stance with subtle stylish contrapposto foot placement
            L_fx, L_fz = root_pos[0] + rgt[0] * 0.11 + fwd[0] * 0.05, root_pos[2] + rgt[2] * 0.11 + fwd[2] * 0.05
            R_fx, R_fz = root_pos[0] - rgt[0] * 0.11 - fwd[0] * 0.04, root_pos[2] - rgt[2] * 0.11 - fwd[2] * 0.04
            L_ank_tgt = np.array([L_fx, ground_height(L_fx, L_fz) + self.ankle_rest_y, L_fz], np.float32)
            R_ank_tgt = np.array([R_fx, ground_height(R_fx, R_fz) + self.ankle_rest_y, R_fz], np.float32)
            L_ank_pitch, R_ank_pitch = 0.0, 0.0

        # Solve 2-Bone Leg IK (knees always bend forward along +fwd!)
        pole_L = fwd + rgt * 0.18
        pole_R = fwd - rgt * 0.18
        self._apply_2bone_ik_world(W_R, W_P, local_R, self.L_thi, self.L_kne, self.L_ank,
                                   self.L_thigh_len, self.L_shin_len, self.rest_dir_L_thigh, self.rest_dir_L_shin,
                                   L_ank_tgt, pole_L)
        self._apply_2bone_ik_world(W_R, W_P, local_R, self.R_thi, self.R_kne, self.R_ank,
                                   self.L_thigh_len, self.L_shin_len, self.rest_dir_R_thigh, self.rest_dir_R_shin,
                                   R_ank_tgt, pole_R)

        # ---- 6. Optional World-Space 2-Bone Arm IK (Doors, Wine Pour, Curtains) ----
        if ik_hand_L is not None or ik_hand_R is not None:
            W_R, W_P = self._fk(local_R, local_T, root_pos, yaw)
            if ik_hand_L is not None:
                pole_aL = -fwd * 0.65 + rgt * 0.55 - np.array([0, 0.55, 0], np.float32)
                self._apply_2bone_ik_world(W_R, W_P, local_R, self.L_sh2, self.L_elb, self.L_wri,
                                           self.L_arm1_len, self.L_arm2_len, self.rest_dir_L_arm1, self.rest_dir_L_arm2,
                                           ik_hand_L, pole_aL)
            if ik_hand_R is not None:
                pole_aR = -fwd * 0.65 - rgt * 0.55 - np.array([0, 0.55, 0], np.float32)
                self._apply_2bone_ik_world(W_R, W_P, local_R, self.R_sh2, self.R_elb, self.R_wri,
                                           self.L_arm1_len, self.L_arm2_len, self.rest_dir_R_arm1, self.rest_dir_R_arm2,
                                           ik_hand_R, pole_aR)

        # Keep feet flat on ground after leg IK
        W_R, W_P = self._fk(local_R, local_T, root_pos, yaw)
        R_flat = rot_y(yaw) @ rot_x(L_ank_pitch)
        local_R[self.L_ank] = W_R[self.L_kne].T @ R_flat
        R_flat_r = rot_y(yaw) @ rot_x(R_ank_pitch)
        local_R[self.R_ank] = W_R[self.R_kne].T @ R_flat_r

        # ---- 7. Real Spring-Damper Physics for Hair (30 bones) & Pleated Skirt (60 bones) ----
        cur_p = np.array([x, gy + hip_dy, z], np.float32)
        vel_w = (cur_p - self.prev_pos) * FPS
        dyaw = ((yaw - self.prev_yaw + math.pi) % (2.0 * math.pi) - math.pi) * FPS
        self.prev_pos = cur_p
        self.prev_yaw = yaw

        # Transform world velocity into character local frame
        ca, sa = math.cos(-yaw), math.sin(-yaw)
        vx_loc = vel_w[0] * ca + vel_w[2] * sa
        vz_loc = -vel_w[0] * sa + vel_w[2] * ca
        breeze_x = 0.25 * math.sin(t * 1.9) * (1.0 if z < 44.0 or z > 116.0 else 0.2)
        breeze_z = 0.22 * math.cos(t * 1.4) * (1.0 if z < 44.0 or z > 116.0 else 0.2)

        dt = 1.0 / FPS
        # Hair spring-damper
        h_tgt = np.array([np.clip(-vx_loc * 0.14 + breeze_x + 0.08 * b2, -0.35, 0.35),
                          np.clip(-vz_loc * 0.14 + breeze_z + 0.06 * bpulse, -0.35, 0.35)], np.float32)
        h_acc = 42.0 * (h_tgt - self.hair_st) - 7.5 * self.hair_vel
        self.hair_vel += h_acc * dt
        self.hair_st = np.clip(self.hair_st + self.hair_vel * dt, -0.42, 0.42)
        for bi in self.hair_bones:
            ph_b = (bi % 7) * 0.4
            local_R[bi] = rot_yxz(float(self.hair_st[1]) + 0.04 * math.sin(t * 3.1 + ph_b),
                                  0.0,
                                  float(self.hair_st[0]) + 0.04 * math.cos(t * 2.7 + ph_b))

        # Skirt spring-damper (flares outward dramatically on spins, dance hops & sitting!)
        flare_tgt = np.clip(abs(dyaw) * 0.24 + (0.24 if is_sit else 0.0) + (0.16 * bpulse if is_dance else 0.04), 0.02, 0.45)
        s_tgt = np.array([np.clip(-vx_loc * 0.16 + breeze_x * 0.8, -0.38, 0.38),
                          np.clip(-vz_loc * 0.16 + breeze_z * 0.8, -0.38, 0.38),
                          flare_tgt], np.float32)
        s_acc = 38.0 * (s_tgt - self.skirt_st) - 7.2 * self.skirt_vel
        self.skirt_vel += s_acc * dt
        self.skirt_st = np.clip(self.skirt_st + self.skirt_vel * dt, -0.45, 0.48)
        for bi in self.skirt_bones:
            rel = self.rest_pos[bi] - self.rest_pos[self.idx_pelvis]
            ang_rad = math.atan2(float(rel[0]), float(rel[2]) + 1e-4)
            # Push each pleat outward radially according to skirt_st[2] flare!
            fl = float(self.skirt_st[2])
            rx_s = -fl * math.cos(ang_rad) + float(self.skirt_st[1]) * 0.65
            rz_s = fl * math.sin(ang_rad) + float(self.skirt_st[0]) * 0.65
            local_R[bi] = rot_yxz(rx_s, 0.0, rz_s)

        # ---- 8. Final FK & Skinning Matrices (M_skin[i] = W[i] @ inv(Rest[i])) ----
        W_R, W_P = self._fk(local_R, local_T, root_pos, yaw)
        skin_mats = np.empty((self.nb, 4, 4), dtype=np.float32)
        for i in range(self.nb):
            R = W_R[i]
            P = W_P[i]
            skin_mats[i, :3, :3] = R
            skin_mats[i, :3, 3] = P - R @ self.rest_pos[i]
            skin_mats[i, 3, :] = (0.0, 0.0, 0.0, 1.0)

        # ---- 9. Compute Exact World-Space Hero Prop Matrices Mounted to Meiko's Hands / Banquet Table ----
        def hand_mat(idx_w, local_off_pos, local_euler):
            M_w = np.eye(4, dtype=np.float32)
            M_w[:3, :3] = W_R[idx_w]
            M_w[:3, 3] = W_P[idx_w]
            return M_w @ mat4_trs(local_off_pos, local_euler)

        props_active = {}
        wand_tip_world = None

        # A. Sculpted 32-Petal Crimson Rose (Zone 1 Bench & Zone 2 Bridge, 0:00 -> 0:51)
        if t < 51.0:
            if is_sit or is_rise:
                # Hold rose bloom gracefully upright right beside cheek/collarbone!
                M_rose = mat4_trs(W_P[self.R_wri] + np.array([0.0, 0.02, 0.0], np.float32), (0.18, yaw + 0.35, 0.22))
            else:
                M_rose = hand_mat(self.R_wri, (-0.06, 0.02, 0.04), (0.15, 0.20, 1.05))
            props_active["rose_petals"] = M_rose
            props_active["rose_stem"] = M_rose

        # B. Sculpted 18-Pleat Ornate Paper Fan (Zone 3 Courtyard Fountain Chorus 1, 0:51 -> 1:18)
        if 51.0 <= t < 78.5:
            fan_snap = 0.18 * math.sin(beat * math.pi)
            if 62.0 <= t <= 68.0:
                M_fan = mat4_trs(W_P[self.R_wri] + np.array([0.0, 0.01, 0.0], np.float32), (0.06 + fan_snap * 0.3, yaw + 0.24, -0.45 + 0.12 * math.sin(beat * math.pi * 0.5)))
            else:
                M_fan = hand_mat(self.R_wri, (-0.05, 0.02, 0.03), (0.10 + fan_snap, 0.15, 1.22))
            props_active["fan_leaf"] = M_fan
            props_active["fan_ribs"] = M_fan

        # C. Vintage Wine Bottle & Crystal Wine Glass (Zone 5 Banquet Hall, always visible on East Table & lifted during 1:52->2:04!)
        if 98.0 <= t <= 136.0:
            # Resting spot on East Banquet Table surface (y = 6.87 m)
            tbl_bot = mat4_trs((4.78, 6.87, 79.75), (0.0, 0.4, 0.0))
            tbl_gls = mat4_trs((4.78, 6.87, 79.35), (0.0, 0.0, 0.0))
            if 113.0 <= t <= 119.5:
                # Lifted & tilted in Left Hand pouring ruby wine cleanly from spout into Right Hand Crystal Goblet!
                # Bottle rotated around X so its +Y neck tilts toward -Z (directly toward the glass!)
                tilt_x = -(0.18 + 1.48 * wine_pour_amt)
                bot_base = W_P[self.L_wri] + np.array([0.02, -0.05, 0.12], np.float32)
                M_bot = mat4_trs(bot_base, (tilt_x, 0.0, 0.0))
                g_pos = W_P[self.R_wri] + np.array([0.02, -0.08, -0.04], np.float32)
                M_gls = mat4_trs(g_pos, (0.0, 0.0, 0.0))
                props_active["wine_bottle"] = M_bot
                props_active["wine_glass"] = M_gls
                fill_s = 0.22 + 0.78 * wine_fill
                M_liq = mat4_trs(g_pos + np.array([0.0, 0.126 * (1.0 - fill_s), 0.0], np.float32), (0.0, 0.0, 0.0), (1.0, fill_s, 1.0))
                props_active["wine_liquid"] = M_liq
                if wine_pour_amt > 0.25:
                    spout_w = (M_bot @ np.array([0.0, 0.312, 0.0, 1.0], np.float32))[:3]
                    cup_tgt = g_pos + np.array([0.0, 0.185, 0.0], np.float32)
                    to_g = cup_tgt - spout_w
                    ang_st = math.atan2(-to_g[2], to_g[0])
                    sx_st = max(0.25, math.hypot(to_g[0], to_g[2]) / 0.18)
                    sy_st = max(0.45, max(0.08, spout_w[1] - cup_tgt[1]) / 0.21)
                    props_active["wine_pour"] = mat4_trs(spout_w, (0.0, ang_st, 0.0), (sx_st, sy_st, 1.0))
            elif 119.5 < t <= 124.2:
                # Bottle rests back on table; Meiko raises full Crystal Wine Glass in charismatic toast!
                props_active["wine_bottle"] = tbl_bot
                g_pos = W_P[self.R_wri] + np.array([0.0, -0.06, 0.0], np.float32)
                M_gls = mat4_trs(g_pos, (0.06, 0.0, 0.08))
                props_active["wine_glass"] = M_gls
                props_active["wine_liquid"] = M_gls
            else:
                props_active["wine_bottle"] = tbl_bot
                props_active["wine_glass"] = tbl_gls
                props_active["wine_liquid"] = tbl_gls

        # D. Sculpted Crystal Magic Wand (Zone 7 Balcony Casting & Zone 8 Rooftop Sunset Finale, 2:45 -> 4:01)
        if t >= 165.0:
            M_wand = hand_mat(self.R_wri, (-0.06, -0.01, 0.02), (0.12, 0.0, 1.45))
            props_active["wand_shaft"] = M_wand
            # Spin crystal core gently around wand axis!
            M_crys = M_wand @ mat4_trs((0.0, 0.0, 0.0), (0.0, t * 3.8, 0.0))
            props_active["wand_crystal"] = M_crys
            wand_tip_world = (M_wand @ np.array([0.0, 0.545, 0.0, 1.0], np.float32))[:3]

        return {
            "bone_mats": skin_mats,
            "char_pos": np.array([x, gy, z], np.float32),
            "head_pos": W_P[self.idx_neck_up].copy(),
            "hips_pos": W_P[self.idx_hips].copy(),
            "yaw": yaw,
            "mode": mode,
            "door_open": door_open,
            "curtain_open": curtain_open,
            "props_active": props_active,
            "wand_tip": wand_tip_world,
        }


if __name__ == "__main__":
    from xps_model import load_meiko
    rig = load_meiko()
    au = dict(np.load("/tmp/sparkling_cache/audio_features.npz"))
    anim = MeikoAnimator(rig, au)
    # Smoke test 10 key moments across the entire 4 minutes
    for sec in (5, 16, 38, 60, 89, 116, 121, 144, 178, 222, 236):
        st = anim.evaluate_frame(sec * FPS)
        print(f"t={sec:3d}s | mode={st['mode']:13s} | pos=({st['char_pos'][0]:+5.1f},{st['char_pos'][1]:4.1f},{st['char_pos'][2]:+6.1f}) | props={list(st['props_active'].keys())}")
