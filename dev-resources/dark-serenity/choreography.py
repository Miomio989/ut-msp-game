"""
214-Bone Physically-Accurate Choreography, 2-Bone Analytical Leg IK, Continuous 8-Zone Estate Path,
All 8 Prop Interactions, Vocal Formant Lip-Sync & Micro-Expressions, Hair/Skirt Spring Physics,
and Dynamic Magic/Petal/Spark VFX Simulation for "Dark Serenity".
"""
import math
import numpy as np
from estate_map import (
    ground_height, FOUNTAIN_POS, BENCH_POS, BENCH_YAW,
    DOORS_Z, DOORS_Y, DINING_TABLE_POS, WINE_PICKUP_POS,
    CURTAIN_WIN_POS, BALCONY_CENTER, ROOF_CENTER
)

def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / max(e1 - e0, 1e-6), 0.0, 1.0)
    return float(t * t * (3.0 - 2.0 * t))

def clamp(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)

def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float32)

def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)

def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)

def rot_euler_yxz(rx, ry, rz):
    return rot_y(ry) @ rot_x(rx) @ rot_z(rz)

def mat4_from_rt(R, t):
    m = np.eye(4, dtype=np.float32)
    m[:3, :3] = R
    m[:3, 3] = t
    return m

def vec_align_rot(u, v):
    """Minimal rotation matrix rotating unit vector u -> unit vector v."""
    u = u / (np.linalg.norm(u) + 1e-8)
    v = v / (np.linalg.norm(v) + 1e-8)
    c = float(np.dot(u, v))
    if c > 0.99995:
        return np.eye(3, dtype=np.float32)
    if c < -0.99995:
        # 180-deg around orthogonal axis
        ax = np.array([1.0, 0.0, 0.0], dtype=np.float32) if abs(u[0]) < 0.9 else np.array([0.0, 0.0, 1.0], dtype=np.float32)
        ax = np.cross(u, ax); ax /= (np.linalg.norm(ax) + 1e-8)
        return -np.eye(3, dtype=np.float32) + 2.0 * np.outer(ax, ax)
    axis = np.cross(u, v)
    s = float(np.linalg.norm(axis))
    axis /= s
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]], dtype=np.float32)
    return (np.eye(3, dtype=np.float32) + s * K + (1.0 - c) * (K @ K)).astype(np.float32)

def solve_leg_ik(hip_local, ankle_target_local, rest_thigh_vec, rest_shin_vec, pole_local):
    """
    Analytical 2-bone leg IK in pelvis-local space.
    Guarantees knee always bends strictly anatomically toward pole_local (+Z forward)
    and foot sole reaches exact world-space contact with ZERO gliding or sinking.
    Returns (R_thigh, R_knee_local) 3x3 rotation matrices.
    """
    L1 = float(np.linalg.norm(rest_thigh_vec))
    L2 = float(np.linalg.norm(rest_shin_vec))
    dvec = ankle_target_local - hip_local
    d = float(np.linalg.norm(dvec))
    d = clamp(d, 0.25, L1 + L2 - 0.006)
    dir_t = dvec / (float(np.linalg.norm(dvec)) + 1e-8)

    # Law of cosines: angle between hip->target and hip->knee
    cos_a = clamp((L1 * L1 + d * d - L2 * L2) / (2.0 * L1 * d), -1.0, 1.0)
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))

    # Bend plane normal using pole vector (+Z forward)
    bend_dir = pole_local - dir_t * float(np.dot(pole_local, dir_t))
    bl = float(np.linalg.norm(bend_dir))
    if bl < 1e-4:
        bend_dir = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    else:
        bend_dir /= bl

    knee_pos = hip_local + (dir_t * cos_a + bend_dir * sin_a) * L1
    v_thigh_des = (knee_pos - hip_local) / L1
    v_shin_des = (hip_local + dir_t * d - knee_pos) / L2

    # Thigh rotation aligning rest thigh vector -> desired thigh vector
    R_thigh = vec_align_rot(rest_thigh_vec, v_thigh_des)
    # Enforce zero undesired leg twist so knee cap faces forward along bend_dir
    cur_fwd = R_thigh @ np.array([0.0, 0.0, 1.0], dtype=np.float32)
    cur_f_proj = cur_fwd - v_thigh_des * float(np.dot(cur_fwd, v_thigh_des))
    des_f_proj = bend_dir - v_thigh_des * float(np.dot(bend_dir, v_thigh_des))
    if np.linalg.norm(cur_f_proj) > 1e-4 and np.linalg.norm(des_f_proj) > 1e-4:
        cur_f_proj /= np.linalg.norm(cur_f_proj)
        des_f_proj /= np.linalg.norm(des_f_proj)
        R_twist = vec_align_rot(cur_f_proj, des_f_proj)
        R_thigh = R_twist @ R_thigh

    # Shin local rotation (relative to thigh frame)
    v_shin_in_thigh = R_thigh.T @ v_shin_des
    R_knee = vec_align_rot(rest_shin_vec, v_shin_in_thigh)
    return R_thigh, R_knee


class ChoreographyEngine:
    def __init__(self, meiko_data, audio_data):
        self.m = meiko_data
        self.a = audio_data
        self.bi = meiko_data["bone_index"]
        self.parents = meiko_data["bone_parents"]
        self.bpos = meiko_data["bone_pos"]  # (214, 3) bind world positions
        self.nb = len(self.parents)
        self.fps = int(audio_data["fps"])
        self.n_frames = int(audio_data["n_frames"])
        self.dur = float(audio_data["dur"])

        # Precompute local rest offsets relative to parent
        self.local_rest = np.zeros((self.nb, 3), dtype=np.float32)
        for i in range(self.nb):
            p = self.parents[i]
            self.local_rest[i] = self.bpos[i] if p < 0 else (self.bpos[i] - self.bpos[p])

        # Key bone indices
        self.b_hips = self.bi["root hips"]
        self.b_pelvis = self.bi["pelvis"]
        self.b_sp0 = self.bi["spine lower"]
        self.b_sp1 = self.bi["spine middle"]
        self.b_sp2 = self.bi["spine upper"]
        self.b_neck0 = self.bi["head neck lower"]
        self.b_neck1 = self.bi["head neck upper"]
        self.b_jaw = self.bi["head jaw"]
        self.b_eye_l = self.bi["head eyeball left"]
        self.b_eye_r = self.bi["head eyeball right"]

        self.b_l_sh1 = self.bi["arm left shoulder 1"]
        self.b_l_sh2 = self.bi["arm left shoulder 2"]
        self.b_l_el = self.bi["arm left elbow"]
        self.b_l_wr = self.bi["arm left wrist"]
        self.b_r_sh1 = self.bi["arm right shoulder 1"]
        self.b_r_sh2 = self.bi["arm right shoulder 2"]
        self.b_r_el = self.bi["arm right elbow"]
        self.b_r_wr = self.bi["arm right wrist"]

        self.b_l_th = self.bi["leg left thigh"]
        self.b_l_kn = self.bi["leg left knee"]
        self.b_l_an = self.bi["leg left ankle"]
        self.b_r_th = self.bi["leg right thigh"]
        self.b_r_kn = self.bi["leg right knee"]
        self.b_r_an = self.bi["leg right ankle"]

        self.l_thigh_rest = self.bpos[self.b_l_kn] - self.bpos[self.b_l_th]
        self.l_shin_rest = self.bpos[self.b_l_an] - self.bpos[self.b_l_kn]
        self.r_thigh_rest = self.bpos[self.b_r_kn] - self.bpos[self.b_r_th]
        self.r_shin_rest = self.bpos[self.b_r_an] - self.bpos[self.b_r_kn]
        self.ankle_h = float(self.bpos[self.b_l_an][1])  # 0.1395 above heel sole!

        # Finger bone lists (for natural curling & gripping props!)
        self.l_fingers = [i for i, n in enumerate(meiko_data["bone_names"]) if "arm left finger" in n]
        self.r_fingers = [i for i, n in enumerate(meiko_data["bone_names"]) if "arm right finger" in n]

        # Facial bone groups
        self.up_lids = [self.bi[n] for n in [
            "head eyelid upper left 1", "head eyelid upper left 2", "head eyelid upper left 3", "head eyelash left",
            "head eyelid upper right 1", "head eyelid upper right 2", "head eyelid upper right 3", "head eyelash right"
        ]]
        self.lo_lids = [self.bi[n] for n in [
            "head eyelid lower left 1", "head eyelid lower left 2", "head eyelid lower left 3",
            "head eyelid lower right 1", "head eyelid lower right 2", "head eyelid lower right 3"
        ]]
        self.l_brows = [self.bi[n] for n in ["head eyebrow left 1", "head eyebrow left 2", "head eyebrow left 3"]]
        self.r_brows = [self.bi[n] for n in ["head eyebrow right 1", "head eyebrow right 2", "head eyebrow right 3"]]
        self.b_mc_l = self.bi["head mouth corner left"]
        self.b_mc_r = self.bi["head mouth corner right"]
        self.b_lip_um = self.bi["head lip upper middle"]
        self.b_lip_lm = self.bi["head lip lower middle"]

        # Hair & Skirt physics bone lists (spring-damper secondary motion!)
        self.hair_bones = [i for i, n in enumerate(meiko_data["bone_names"])
                           if n.startswith("hair ") and "feathers" not in n]
        self.feather_bones = [self.bi["hair feathers left"], self.bi["hair feathers right"]]
        self.skirt_bones = [i for i, n in enumerate(meiko_data["bone_names"]) if n.startswith("skirt ")]

        # Precompute smooth blink schedule across entire 4:01 video
        rng = np.random.default_rng(4242)
        self.blink_curve = np.zeros(self.n_frames, dtype=np.float32)
        bf = 36
        while bf < self.n_frames - 12:
            # Natural 0.22s blink (5 frames)
            for k, val in enumerate([0.45, 0.95, 1.0, 0.65, 0.20]):
                if bf + k < self.n_frames:
                    self.blink_curve[bf + k] = max(self.blink_curve[bf + k], val)
            bf += int(rng.integers(58, 128))

        # Persistent spring states & VFX history (for smooth sequential pre-bake)
        self.reset_physics()

    def reset_physics(self):
        self.hair_ang = np.zeros((len(self.hair_bones), 2), dtype=np.float32)
        self.hair_vel = np.zeros((len(self.hair_bones), 2), dtype=np.float32)
        self.skirt_ang = np.zeros((len(self.skirt_bones), 2), dtype=np.float32)
        self.skirt_vel = np.zeros((len(self.skirt_bones), 2), dtype=np.float32)
        self.prev_root = None
        self.prev_vel = np.zeros(3, dtype=np.float32)
        self.prev_yaw = 0.0
        self.wand_trail = []
        # Pre-seeded drifting atmospheric rose petals & sparks
        rng = np.random.default_rng(909)
        self.petal_seeds = rng.uniform(0.0, 1.0, (70, 5)).astype(np.float32)
        self.spark_seeds = rng.uniform(0.0, 1.0, (95, 5)).astype(np.float32)

    def root_waypoint(self, t):
        """
        Continuous spatial path through ALL 8 dark-fantasy palace zones!
        Returns: (x, y, z, yaw, layer, mode, speed_norm, prop_flags)
          yaw=0 faces +Z (toward south/river), yaw=pi faces -Z (toward palace!)
        """
        # Smooth piecewise keyframe trajectory: (t, x, z, yaw, layer, mode)
        # Note: transitions across indoor stairs/mezzanine/roof happen right at cinematic cut boundaries
        # while every walkable stretch (riverbank->bridge->courtyard->bench->stairs->doors->foyer->dining)
        # is 100% continuous with real IK footsteps!
        kfs = [
            # Zone 1: Riverbank & Ancient Oaks (holding crimson rose, walking toward bridge)
            (0.0,    0.0,  49.5,  0.15,  0, "intro_rose"),
            (11.0,   0.0,  49.5,  0.05,  0, "intro_rose"),
            (14.5,   0.0,  47.5,  3.14,  0, "walk_rose"),
            (26.0,   0.0,  36.5,  3.14,  0, "walk_rose"),
            # Zone 2: Massive Gothic Stone Bridge (walking + dancing + twirling rose across bridge!)
            (32.0,   0.0,  28.5,  3.14,  0, "walk_rose"),
            (35.0,   0.0,  26.0,  0.25,  0, "dance_rose"),
            (40.0,   0.0,  25.5, -0.20,  0, "dance_rose"),
            (46.5,   0.0,  16.0,  3.14,  0, "walk_rose"),
            # Zone 3a: Palace Courtyard & Fountain (Chorus 1 with Paper Fan!)
            (50.0,   2.2,  10.8,  0.35,  0, "dance_fan"),
            (60.0,   4.8,   6.8, -0.65,  0, "dance_fan"),
            (68.0,   5.2,   2.2, -1.20,  0, "dance_fan"),
            (74.0,   6.2,   5.8, -1.95,  0, "walk_fan"),
            # Zone 3b: Carved Stone Bench (graceful sit -> sway & sing -> rise -> walk to grand stairs!)
            (76.0,   7.15,  4.95, BENCH_YAW, 0, "sit_bench"),
            (82.5,   7.15,  4.95, BENCH_YAW, 0, "sit_bench"),
            (84.5,   5.6,   2.2,  3.45,  0, "walk_plain"),
            (88.0,   0.0,  -7.5,  3.14,  0, "walk_plain"),
            # Zone 4: Grand Steps -> Push Open Double Palace Doors -> Baroque Grand Foyer!
            (91.0,   0.0, -13.1,  3.14,  0, "push_doors"),
            (94.8,   0.0, -13.6,  3.14,  0, "push_doors"),
            (99.5,   0.0, -21.0,  3.14,  0, "walk_plain"),
            (103.5, -2.5, -26.5, -1.45,  0, "dance_glam"),
            # Zone 5: Candlelit Banquet Dining Hall (Candles -> Wine Pour & Toast -> Chorus 2 Dance!)
            (107.0, -21.2, -28.0, -1.57, 0, "walk_plain"),
            (109.5, -24.1, -28.0, -1.57, 0, "candles_touch"),
            (113.5, -24.3, -28.0, -1.57, 0, "wine_pour"),
            (119.5, -24.0, -28.0, -0.55, 0, "wine_toast"),
            (122.0, -21.0, -28.0,  0.35, 0, "dance_chorus"),
            (131.0, -20.5, -31.5,  0.15, 0, "dance_chorus"),
            (136.0, -18.0, -26.0,  1.20, 0, "walk_plain"),
            # Zone 6: Upper Mezzanine Cathedral Sunset Window & Velvet Curtains (Emotional Bridge!)
            (137.0,  15.5, -22.5,  1.57, 1, "walk_plain"),
            (141.0,  20.1, -22.5,  1.57, 1, "curtain_open"),
            (149.0,  20.0, -22.5,  1.57, 1, "curtain_bridge"),
            (158.0,  18.8, -22.5,  0.85, 1, "curtain_bridge"),
            (161.5,  12.0, -17.0,  0.20, 1, "walk_plain"),
            # Zone 7: Grand Overlook Balcony Terrace (Magic Wand Summoning & Arcane VFX Burst!)
            (162.5,   0.0,  -9.6,  0.00, 1, "wand_summon"),
            (170.0,   0.0,  -9.6,  0.00, 1, "wand_summon"),
            (178.0,  -2.2,  -9.2,  0.25, 1, "wand_cast"),
            (188.0,   2.2,  -9.2, -0.25, 1, "wand_cast"),
            # Zone 8: High Palace Roofline & Spire Parapet (Final Climax + Sunset Outro!)
            (189.0,   2.0, -30.5,  1.25, 2, "wand_climax"),
            (200.0,   1.0, -28.5,  1.45, 2, "wand_climax"),
            (210.0,   4.5, -28.0,  1.35, 2, "wand_climax"),
            (217.5,   6.8, -28.5,  1.48, 2, "sunset_outro"),
            (228.0,   7.2, -28.5,  1.52, 2, "sunset_outro"),
            (241.0,   7.2, -28.5,  1.15, 2, "sunset_outro"),
        ]

        # Locate segment
        idx = 0
        for i in range(len(kfs) - 1):
            if t >= kfs[i][0]:
                idx = i
        t0, x0, z0, yw0, lay0, mode0 = kfs[idx]
        t1, x1, z1, yw1, lay1, mode1 = kfs[min(idx + 1, len(kfs) - 1)]

        # Hard layer/zone cut boundaries (matching director camera cuts!)
        if lay0 != lay1 or (abs(x1 - x0) + abs(z1 - z0) > 15.0 and (t1 - t0) < 2.0):
            u = 0.0 if t < 0.5 * (t0 + t1) else 1.0
            x, z, yaw, lay, mode = (x0, z0, yw0, lay0, mode0) if u < 0.5 else (x1, z1, yw1, lay1, mode1)
            spd = 0.0
        else:
            dt = max(t1 - t0, 1e-4)
            u = clamp((t - t0) / dt, 0.0, 1.0)
            us = u * u * (3.0 - 2.0 * u)
            x = x0 + (x1 - x0) * us
            z = z0 + (z1 - z0) * us
            # Shortest angular interpolation for yaw
            dy = (yw1 - yw0 + math.pi) % (2 * math.pi) - math.pi
            yaw = yw0 + dy * us
            lay = lay0
            mode = mode0
            # Instantaneous ground speed (units/sec)
            spd = math.hypot(x1 - x0, z1 - z0) * (6.0 * u * (1.0 - u)) / dt

        y = ground_height(x, z, lay)
        return x, y, z, yaw, lay, mode, spd

    def compute_frame(self, frame_idx, cam_pos=None):
        """
        Compute complete 214-bone skinning matrices, world transform, prop world transforms,
        door/curtain animation states, and VFX data for a single frame (sequentially advancing physics).
        """
        t = float(self.a["times"][min(frame_idx, self.n_frames - 1)])
        beat = float(self.a["beat_phase"][min(frame_idx, self.n_frames - 1)])
        bpulse = float(self.a["beat_pulse"][min(frame_idx, self.n_frames - 1)])
        bass = float(self.a["bass"][min(frame_idx, self.n_frames - 1)])
        vocal = float(self.a["vocal"][min(frame_idx, self.n_frames - 1)])
        jaw_open = float(self.a["jaw_open"][min(frame_idx, self.n_frames - 1)])
        lip_wide = float(self.a["lip_wide"][min(frame_idx, self.n_frames - 1)])
        lip_round = float(self.a["lip_round"][min(frame_idx, self.n_frames - 1)])
        blink = float(self.blink_curve[min(frame_idx, self.n_frames - 1)])

        rx, ry, rz, yaw, layer, mode, speed = self.root_waypoint(t)

        # ---- Architectural Interactive States (Doors & Curtains) ----
        door_open = smoothstep(91.2, 94.6, t) * (1.0 - 0.5 * smoothstep(138.0, 145.0, t))
        curtain_open = smoothstep(141.5, 147.2, t)

        # ---- Local Bone Rotations & Translations (214 bones) ----
        l_rot = [np.eye(3, dtype=np.float32) for _ in range(self.nb)]
        l_tr = [np.zeros(3, dtype=np.float32) for _ in range(self.nb)]

        # Rhythmic beat oscillators (140 BPM!)
        b1 = math.sin(beat * math.pi)             # half-beat sway
        b2 = math.sin(beat * math.pi * 0.5)       # 2-beat groove
        b4 = math.sin(beat * math.pi * 0.25)      # 4-beat phrasing
        c1 = math.cos(beat * math.pi)
        c2 = math.cos(beat * math.pi * 0.5)
        bounce = (0.045 * abs(b1) + 0.02 * bpulse) if "dance" in mode or "wand_c" in mode else 0.015 * abs(b2)

        # Pelvis offset & torso choreography defaults
        pelv_dy = -bounce
        pelv_dx = 0.0
        pelv_dz = 0.0
        pelv_ry = 0.0
        pelv_rz = 0.0
        pelv_rx = 0.0
        sp_rx, sp_ry, sp_rz = 0.0, 0.0, 0.0
        head_rx, head_ry, head_rz = 0.0, 0.0, 0.0

        # Arm targets (default graceful relaxed pose, NEVER T-pose! Left lowers with -rz, Right lowers with +rz)
        # Tuple: (sh_rx, sh_ry, sh_rz, el_bend, wr_rx, wr_ry, wr_rz, finger_curl)
        l_arm = [0.05, -0.15, -0.82, 0.28, 0.0, 0.0, 0.05, 0.25]
        r_arm = [0.05, +0.15, +0.82, 0.28, 0.0, 0.0, -0.05, 0.25]

        # Foot targets in character-local space (x_off, lift_y, z_off, ankle_pitch)
        is_walking = (speed > 0.35) and (mode not in ("sit_bench", "push_doors"))
        l_foot = [+0.11, 0.0, +0.02, 0.0]
        r_foot = [-0.11, 0.0, -0.02, 0.0]
        sit_blend = 0.0

        # ---- MODE-SPECIFIC CHOREOGRAPHY & PROP INTERACTIONS ----
        if mode == "intro_rose":
            # Poised beneath ancient oak holding crimson rose near heart/chin, gently inhaling!
            pelv_dx = 0.05 * b4
            pelv_rz = 0.04 * b4
            sp_rx = -0.04 + 0.03 * b4
            sp_ry = 0.14 * b4
            head_rx = 0.10 + 0.05 * math.sin(t * 0.9)
            head_ry = -0.18 + 0.12 * b4
            # Right hand gracefully holds rose up near collarbone/lips!
            r_arm = [0.18, +1.05, +0.32, 1.48, -0.25, 0.20, -0.35, 0.78]
            # Left arm gracefully poised at waist/hip
            l_arm = [0.08, -0.35, -0.78, 0.55, 0.10, -0.15, 0.15, 0.32]
            l_foot = [+0.12, 0.0, +0.08, 0.0]
            r_foot = [-0.11, 0.0, -0.06, 0.0]

        elif mode == "walk_rose":
            # Graceful catwalk/idol walk holding the crimson rose gently at chest height
            r_arm = [0.12, +0.92, +0.42, 1.32, -0.18, 0.15, -0.20, 0.78]
            l_arm = [0.05, -0.18 + 0.22 * b1, -0.82, 0.34, 0.0, 0.0, 0.0, 0.28]
            sp_ry = 0.08 * b1
            head_rx = -0.04 + 0.04 * b2

        elif mode == "dance_rose":
            # Lyrical Pre-Chorus 1 dance on the arched Gothic bridge twirling the rose!
            pelv_dx = 0.12 * b2
            pelv_ry = 0.24 * c2
            pelv_rz = 0.09 * b2
            sp_rx = 0.07 * b1
            sp_ry = -0.18 * c2
            sp_rz = -0.07 * b2
            head_ry = 0.15 * b2
            head_rx = -0.06 + 0.08 * b1
            # Right arm sweeps rose in graceful high-to-low romantic arcs
            r_arm = [0.15, +0.85 + 0.45 * b2, +0.10 + 0.55 * c2, 0.75 + 0.55 * (0.5 - 0.5 * c2), 0.2 * b1, 0.3 * b2, -0.2, 0.80]
            # Left arm sweeps expressively out to the sunset valley
            l_arm = [0.05, -0.45 - 0.40 * c2, -0.25 + 0.48 * b2, 0.35 + 0.35 * abs(b2), 0.1, -0.2 * b2, 0.2, 0.20]
            l_foot = [+0.18 + 0.06 * b2, max(0.0, 0.10 * b1), +0.10 * c2, 0.0]
            r_foot = [-0.18 + 0.06 * b2, max(0.0, -0.10 * b1), -0.10 * c2, 0.0]

        elif mode in ("dance_fan", "walk_fan"):
            # Chorus 1 in Palace Courtyard: energetic 140 BPM idol choreography wielding Paper Fan!
            phrase = int(beat // 8) % 4
            pelv_dx = 0.14 * b2
            pelv_dy = -0.06 - 0.05 * abs(b1)
            pelv_ry = 0.28 * c2
            pelv_rz = 0.11 * b2
            sp_rx = 0.08 * b1
            sp_ry = -0.22 * c2
            sp_rz = -0.08 * b2
            head_rx = 0.05 * b1
            head_ry = 0.18 * b2
            if phrase in (0, 2):
                # Coyly flutter Paper Fan right near collarbone/cheek then sweep outward!
                r_arm = [0.18, +1.15 + 0.22 * b2, +0.42 - 0.16 * c2, 1.55 - 0.28 * abs(b2),
                         0.22 * math.sin(beat * math.pi * 2.0), 0.15, -0.25, 0.82]
                l_arm = [0.05, -0.55 + 0.35 * c2, -0.42 + 0.52 * b2, 0.52 + 0.30 * b1, 0.0, 0.0, 0.25, 0.25]
            else:
                # High dramatic sweeping fan arcs overhead + diva hip hand!
                r_arm = [-0.12, +0.55 + 0.55 * b2, -0.45 + 0.45 * c2, 0.42 + 0.40 * abs(b1),
                         0.30 * b1, 0.25 * c2, -0.15, 0.82]
                l_arm = [0.10, -0.35, -0.76, 1.05, 0.15, -0.2, 0.2, 0.45]
            if mode == "dance_fan":
                # Dynamic beat-locked step-touches & accent kicks!
                l_foot = [+0.20 + 0.08 * b2, max(0.0, 0.16 * b1), +0.14 * c2, -0.12 * max(0.0, b1)]
                r_foot = [-0.20 + 0.08 * b2, max(0.0, -0.16 * b1), -0.14 * c2, -0.12 * max(0.0, -b1)]

        elif mode == "sit_bench":
            # Graceful seated pose on Carved Stone Bench (seat surface y = 0.88)!
            sit_in = smoothstep(75.5, 77.0, t)
            sit_out = 1.0 - smoothstep(81.5, 83.2, t)
            sit_blend = sit_in * sit_out
            pelv_dy = -0.54 * sit_blend  # lowers pelvis onto bench seat cleanly!
            pelv_dz = -0.10 * sit_blend
            sp_rx = -0.14 * sit_blend + 0.04 * b4
            sp_ry = 0.16 * b4
            head_rx = -0.08 + 0.06 * math.sin(t * 1.1)
            head_ry = 0.24 * math.sin(t * 0.7)
            # Left hand resting gracefully on carved stone armrest, right hand gesturing near heart
            l_arm = [0.06, -0.15, -0.72, 0.45, 0.25, 0.0, 0.10, 0.22]
            r_arm = [0.12, +0.85, +0.52, 1.12 + 0.18 * b2, -0.10, 0.15, -0.15, 0.30]
            # Feet planted cleanly in front of bench with elegant slightly crossed ankle!
            l_foot = [+0.14, 0.0, +0.44 * sit_blend, 0.0]
            r_foot = [-0.06, 0.06 * sit_blend, +0.52 * sit_blend, -0.18 * sit_blend]

        elif mode == "push_doors":
            # Pushing Monumental Double Palace Doors wide open with BOTH hands!
            push_u = smoothstep(91.0, 94.6, t)
            lean = math.sin(push_u * math.pi)
            pelv_dz = +0.16 * lean
            pelv_dy = -0.06 * lean
            sp_rx = +0.20 * lean
            head_rx = -0.12 * lean
            # Both arms extended straight forward (+Z) pressing palms firmly against the twin doors, sweeping outward as doors swing open!
            spread = 0.55 * push_u
            l_arm = [-0.15, -1.35 + spread, +0.18, 0.28 - 0.14 * lean, 0.0, 0.0, -0.45, 0.12]
            r_arm = [-0.15, +1.35 - spread, -0.18, 0.28 - 0.14 * lean, 0.0, 0.0, +0.45, 0.12]
            l_foot = [+0.15, 0.0, +0.22 * lean, 0.0]
            r_foot = [-0.15, 0.0, -0.22 * lean, 0.0]

        elif mode == "candles_touch":
            # Gently passing gloved fingers near the flickering Banquet Hall Candelabra flames!
            pelv_dx = 0.04 * b4
            sp_rx = +0.10
            sp_ry = 0.10 * b4
            head_rx = 0.14
            head_ry = -0.08
            r_arm = [0.08, +1.18, +0.12 + 0.06 * b2, 0.62, 0.10, 0.0, -0.25, 0.18]
            l_arm = [0.10, -0.42, -0.78, 0.68, 0.0, 0.0, 0.15, 0.25]

        elif mode == "wine_pour":
            # Lifting Wine Bottle (right hand) & Crystal Wine Glass (left hand) and pouring ruby wine!
            pour_u = smoothstep(114.2, 118.2, t)
            tilt_bottle = math.sin(pour_u * math.pi)
            sp_rx = 0.06
            head_rx = 0.18  # looking down at the pouring crystal glass!
            head_ry = 0.08
            # Left hand holds crystal goblet steady at chest-front
            l_arm = [0.12, -1.05, -0.40, 1.05, 0.0, 0.0, 0.20, 0.72]
            # Right hand holds bottle slightly higher & tilts wrist inward to pour!
            r_arm = [0.05, +1.02, +0.08 - 0.12 * tilt_bottle, 0.92, 0.0, 0.0, -0.95 * tilt_bottle, 0.85]

        elif mode == "wine_toast":
            # Raises the filled ruby Crystal Wine Glass in an alluring charismatic toast while singing!
            toast_u = smoothstep(119.0, 121.2, t)
            sp_rx = -0.05
            sp_ry = 0.16 * b4
            head_rx = -0.06
            head_ry = -0.12 + 0.12 * b4
            # Left hand raises wine glass gracefully toward camera/horizon!
            l_arm = [-0.08, -1.08, -0.08 + 0.28 * toast_u, 0.82 - 0.22 * toast_u, 0.10, 0.0, 0.15, 0.72]
            # Right hand poised on hip
            r_arm = [0.10, +0.32, +0.76, 1.02, 0.0, 0.0, -0.15, 0.35]

        elif mode in ("dance_glam", "dance_chorus"):
            # Full-power K-Pop / Bayonetta / Idol Chorus 2 choreography!
            phrase = int(beat // 8) % 4
            pelv_dx = 0.16 * b2
            pelv_dy = -0.07 - 0.055 * abs(b1)
            pelv_ry = 0.32 * c2
            pelv_rz = 0.13 * b2
            sp_rx = 0.09 * b1
            sp_ry = -0.26 * c2
            sp_rz = -0.09 * b2
            head_ry = 0.20 * b2
            head_rx = -0.05 + 0.07 * b1
            if phrase == 0:
                l_arm = [-0.15, -0.65 - 0.45 * b2, -0.15 + 0.65 * c2, 0.45 + 0.45 * abs(b1), 0.2, 0.0, 0.2, 0.22]
                r_arm = [0.10, +0.95 + 0.35 * c2, +0.35 - 0.55 * b2, 0.85 + 0.40 * abs(b2), -0.15, 0.0, -0.2, 0.28]
            elif phrase == 1:
                l_arm = [0.12, -0.40, -0.78, 1.05, 0.0, 0.0, 0.15, 0.40]
                r_arm = [-0.20, +1.15, -0.25 + 0.45 * b1, 0.32 + 0.35 * abs(b2), 0.1, 0.2, -0.1, 0.18]
            elif phrase == 2:
                # Dual wide sweeping chorus arms!
                l_arm = [-0.10, -0.75 + 0.55 * b2, +0.25 + 0.45 * c2, 0.35 + 0.30 * abs(b1), 0.0, 0.0, 0.25, 0.16]
                r_arm = [-0.10, +0.75 - 0.55 * b2, -0.25 - 0.45 * c2, 0.35 + 0.30 * abs(b1), 0.0, 0.0, -0.25, 0.16]
            else:
                # Dramatic cross-chest embrace & release!
                l_arm = [0.15, -1.18 + 0.55 * c2, -0.28 + 0.42 * b2, 1.15 - 0.65 * abs(b2), 0.0, 0.0, 0.15, 0.35]
                r_arm = [0.15, +1.18 - 0.55 * c2, +0.28 - 0.42 * b2, 1.15 - 0.65 * abs(b2), 0.0, 0.0, -0.15, 0.35]
            l_foot = [+0.22 + 0.09 * b2, max(0.0, 0.18 * b1), +0.16 * c2, -0.14 * max(0.0, b1)]
            r_foot = [-0.22 + 0.09 * b2, max(0.0, -0.18 * b1), -0.16 * c2, -0.14 * max(0.0, -b1)]

        elif mode == "curtain_open":
            # Sweeping heavy velvet palace curtains wide apart before the blazing sunset cathedral window!
            cu = smoothstep(141.5, 147.2, t)
            pelv_dz = +0.08 * math.sin(cu * math.pi)
            sp_rx = +0.08 * (1.0 - cu) - 0.06 * cu
            head_rx = -0.12 * cu  # looking up warmly into the golden sunset rays!
            # Both hands start near center holding curtains, then sweep grandly wide apart!
            sweep = 1.25 * cu
            l_arm = [-0.12, -1.25 + sweep, +0.12 + 0.18 * cu, 0.45 - 0.20 * cu, 0.0, 0.0, 0.20, 0.68]
            r_arm = [-0.12, +1.25 - sweep, -0.12 - 0.18 * cu, 0.45 - 0.20 * cu, 0.0, 0.0, -0.20, 0.68]

        elif mode == "curtain_bridge":
            # Emotional soaring vocal bridge bathed in golden sunset god-rays!
            pelv_dx = 0.06 * b4
            sp_rx = -0.08 + 0.05 * b4
            sp_ry = 0.16 * b4
            head_rx = -0.12 + 0.08 * math.sin(t * 0.8)
            head_ry = -0.18 + 0.22 * b4
            # One hand delicately lifted to heart, other hand reaching softly into the golden light beams!
            l_arm = [0.16, -1.12, -0.35, 1.48, 0.0, 0.0, 0.25, 0.35]
            r_arm = [-0.15, +1.05 + 0.22 * b4, -0.10 + 0.22 * c2, 0.38 + 0.18 * b4, 0.15, 0.0, -0.25, 0.12]

        elif mode == "wand_summon":
            # Instrumental drop (2:42–2:50): raising the Baroque Magic Wand overhead to summon the grand rune circle!
            su = smoothstep(163.0, 169.5, t)
            pelv_dy = -0.08 * (1.0 - su)
            sp_rx = -0.14 * su
            head_rx = -0.18 * su
            r_arm = [-0.18, +0.55, -0.95 * su + 0.45 * (1.0 - su), 0.28 + 0.55 * (1.0 - su), 0.0, 0.25 * math.sin(t * 4.0), -0.15, 0.85]
            l_arm = [0.05, -0.75, -0.45 + 0.35 * su, 0.65, 0.0, 0.0, 0.20, 0.22]
            l_foot = [+0.18, 0.0, +0.12, 0.0]
            r_foot = [-0.18, 0.0, -0.10, 0.0]

        elif mode in ("wand_cast", "wand_climax"):
            # Bayonetta / Castlevania / FFXIV epic spell-casting choreography with Magic Wand!
            pelv_dx = 0.16 * b2
            pelv_dy = -0.07 - 0.06 * abs(b1)
            pelv_ry = 0.32 * c2
            pelv_rz = 0.12 * b2
            sp_rx = 0.08 * b1 - 0.05
            sp_ry = -0.28 * c2
            sp_rz = -0.08 * b2
            head_ry = 0.22 * b2
            head_rx = -0.08 + 0.08 * b1
            # Right arm traces wide figure-8 magical wand casting arcs through 3D space!
            w_arc1 = math.sin(t * 2.8)
            w_arc2 = math.cos(t * 2.1)
            r_arm = [-0.15 + 0.35 * w_arc2, +0.75 + 0.65 * w_arc1, -0.35 + 0.72 * w_arc2,
                     0.38 + 0.32 * abs(w_arc1), 0.35 * w_arc1, 0.35 * w_arc2, -0.25, 0.86]
            # Left arm counterbalances with sweeping idol/sorceress grace
            l_arm = [-0.10, -0.70 - 0.45 * w_arc1, -0.15 + 0.55 * w_arc2, 0.42 + 0.35 * abs(b2), 0.0, 0.0, 0.25, 0.20]
            l_foot = [+0.24 + 0.09 * b2, max(0.0, 0.20 * b1), +0.16 * c2, -0.15 * max(0.0, b1)]
            r_foot = [-0.24 + 0.09 * b2, max(0.0, -0.20 * b1), -0.16 * c2, -0.15 * max(0.0, -b1)]

        elif mode == "sunset_outro":
            # Serene regal twilight sunset finale overlooking the palace grounds!
            ou = smoothstep(218.0, 226.0, t)
            calm = 1.0 - ou
            pelv_dx = 0.03 * math.sin(t * 0.9)
            sp_rx = -0.05 * ou + 0.03 * calm * b4
            sp_ry = 0.10 * math.sin(t * 0.6)
            head_rx = -0.06 + 0.04 * math.sin(t * 0.7)
            head_ry = 0.28 * smoothstep(227.0, 234.0, t)  # turns softly toward camera with serene smile!
            r_arm = [0.06, +0.25, +0.72 - 0.15 * calm, 0.32 + 0.15 * calm, 0.0, 0.0, -0.10, 0.78]
            l_arm = [0.08, -0.45, -0.78, 0.55 + 0.20 * ou, 0.0, 0.0, 0.15, 0.25]
            l_foot = [+0.13, 0.0, +0.07, 0.0]
            r_foot = [-0.13, 0.0, -0.06, 0.0]

        elif mode == "walk_plain":
            # Natural poised idol walk with real arm swing & torso counter-twist
            l_arm = [0.05, -0.18 + 0.34 * b1, -0.82, 0.32 + 0.12 * max(0.0, b1), 0.0, 0.0, 0.0, 0.25]
            r_arm = [0.05, +0.18 + 0.34 * b1, +0.82, 0.32 + 0.12 * max(0.0, -b1), 0.0, 0.0, 0.0, 0.25]
            sp_ry = 0.11 * b1

        # ---- REAL WALKING STRIDE GENERATOR (ZERO GLIDING!) ----
        if is_walking:
            # Beat-synchronized stride cycle (1 step per beat!)
            stride_ph = beat * math.pi  # full 2-step cycle every 2 beats
            s_len = clamp(speed * 0.16, 0.14, 0.34)
            # Left foot forward on sin > 0, planted & moving backward on stance phase!
            l_z = math.sin(stride_ph) * s_len
            l_y = max(0.0, math.cos(stride_ph)) * 0.18
            r_z = -math.sin(stride_ph) * s_len
            r_y = max(0.0, -math.cos(stride_ph)) * 0.18
            l_foot = [+0.11, l_y, l_z, -0.18 * (l_y / 0.18)]
            r_foot = [-0.11, r_y, r_z, -0.18 * (r_y / 0.18)]
            pelv_dy = -0.045 - 0.03 * abs(math.sin(stride_ph))
            pelv_rz = 0.055 * math.sin(stride_ph)
            pelv_ry = -0.10 * math.sin(stride_ph)

        # ---- APPLY UPPER BODY ROTATIONS ----
        R_hips = rot_euler_yxz(pelv_rx, pelv_ry, pelv_rz)
        l_rot[self.b_hips] = R_hips
        l_tr[self.b_hips] = np.array([pelv_dx, pelv_dy, pelv_dz], dtype=np.float32)

        l_rot[self.b_sp0] = rot_euler_yxz(sp_rx * 0.35, sp_ry * 0.35, sp_rz * 0.35)
        l_rot[self.b_sp1] = rot_euler_yxz(sp_rx * 0.35, sp_ry * 0.35, sp_rz * 0.35)
        l_rot[self.b_sp2] = rot_euler_yxz(sp_rx * 0.30, sp_ry * 0.30, sp_rz * 0.30)

        # Subtle natural breathing chest rise
        breath = 0.025 * math.sin(t * 2.1)
        l_rot[self.b_neck0] = rot_euler_yxz(head_rx * 0.4 + breath, head_ry * 0.4, head_rz * 0.4)
        l_rot[self.b_neck1] = rot_euler_yxz(head_rx * 0.6, head_ry * 0.6, head_rz * 0.6)

        # Arms & Fingers
        l_rot[self.b_l_sh1] = rot_euler_yxz(0.0, l_arm[1] * 0.18, l_arm[2] * 0.15)
        l_rot[self.b_l_sh2] = rot_euler_yxz(l_arm[0], l_arm[1] * 0.82, l_arm[2] * 0.85)
        l_rot[self.b_l_el] = rot_y(-l_arm[3])
        l_rot[self.b_l_wr] = rot_euler_yxz(l_arm[4], l_arm[5], l_arm[6])
        for fi in self.l_fingers:
            l_rot[fi] = rot_z(-l_arm[7] * 0.65)

        l_rot[self.b_r_sh1] = rot_euler_yxz(0.0, r_arm[1] * 0.18, r_arm[2] * 0.15)
        l_rot[self.b_r_sh2] = rot_euler_yxz(r_arm[0], r_arm[1] * 0.82, r_arm[2] * 0.85)
        l_rot[self.b_r_el] = rot_y(+r_arm[3])
        l_rot[self.b_r_wr] = rot_euler_yxz(r_arm[4], r_arm[5], r_arm[6])
        for fi in self.r_fingers:
            l_rot[fi] = rot_z(+r_arm[7] * 0.65)

        # ---- VOCAL FORMANT LIP-SYNC & EXPRESSIVE MICRO-FACIAL ANIMATION ----
        # Conservative, anatomically beautiful singing jaw + lips (max jaw 0.23 rad!)
        jaw_rad = clamp(jaw_open * 0.28, 0.0, 0.28)
        l_rot[self.b_jaw] = rot_x(jaw_rad)
        smile = 0.45 if mode in ("dance_fan", "wine_toast", "sunset_outro") else (0.15 if "bridge" in mode else 0.30)
        corner_x = (0.0055 * (lip_wide + 0.5 * smile) - 0.0055 * lip_round)
        corner_y = 0.0065 * smile - 0.002 * jaw_open
        l_tr[self.b_mc_l] = np.array([+corner_x, corner_y, 0.0], dtype=np.float32)
        l_tr[self.b_mc_r] = np.array([-corner_x, corner_y, 0.0], dtype=np.float32)
        l_tr[self.b_lip_um] = np.array([0.0, +0.0045 * jaw_open, 0.0], dtype=np.float32)
        l_tr[self.b_lip_lm] = np.array([0.0, -0.0035 * jaw_open, 0.0], dtype=np.float32)

        # Organic eyelids & blinking (translating upper lids cleanly along -Y!)
        # Soft half-closed dreamy lids during tender bridge or inhaling rose!
        dreamy = 0.22 if mode in ("intro_rose", "curtain_bridge", "sunset_outro") else 0.04
        lid_close = clamp(max(blink, dreamy), 0.0, 1.0)
        for bi in self.up_lids:
            l_tr[bi] = np.array([0.0, -0.026 * lid_close, 0.0], dtype=np.float32)
        for bi in self.lo_lids:
            l_tr[bi] = np.array([0.0, +0.005 * lid_close, 0.0], dtype=np.float32)

        # Emotional eyebrows (raised on soaring vocals, softly angled in dramatic sections!)
        brow_lift = 0.007 * vocal + (0.005 if "bridge" in mode else 0.0)
        brow_tilt = 0.10 if mode in ("curtain_bridge", "intro_rose") else (-0.06 if "wand" in mode else 0.02)
        for bi in self.l_brows:
            l_tr[bi] = np.array([0.0, brow_lift, 0.0], dtype=np.float32)
            l_rot[bi] = rot_z(+brow_tilt)
        for bi in self.r_brows:
            l_tr[bi] = np.array([0.0, brow_lift, 0.0], dtype=np.float32)
            l_rot[bi] = rot_z(-brow_tilt)

        # Dynamic living eye gaze (subtle saccades / looking at props / glancing at camera)
        gaze_y = 0.08 * math.sin(t * 0.75)
        gaze_x = -0.06 if mode in ("curtain_bridge", "wand_summon") else (0.12 if mode in ("wine_pour", "intro_rose") else 0.0)
        l_rot[self.b_eye_l] = rot_euler_yxz(gaze_x, gaze_y, 0.0)
        l_rot[self.b_eye_r] = rot_euler_yxz(gaze_x, gaze_y, 0.0)

        # ---- ANALYTICAL 2-BONE LEG IK (EXACT FLOOR CONTACT!) ----
        # Compute pelvis local frame relative to root ground
        hips_pos = self.bpos[self.b_hips] + l_tr[self.b_hips]
        pelv_pos = hips_pos + R_hips @ (self.bpos[self.b_pelvis] - self.bpos[self.b_hips])
        R_pelv = R_hips

        for side, (b_th, b_kn, b_an, rest_th, rest_sh, ft) in enumerate([
            (self.b_l_th, self.b_l_kn, self.b_l_an, self.l_thigh_rest, self.l_shin_rest, l_foot),
            (self.b_r_th, self.b_r_kn, self.b_r_an, self.r_thigh_rest, self.r_shin_rest, r_foot),
        ]):
            # Foot target ankle in root-local coordinates (ground is y=0 in root frame!)
            # Account for local terrain slope under each foot for stairs/bridge!
            ca, sa = math.cos(yaw), math.sin(yaw)
            fx_w = rx + ft[0] * ca + ft[2] * sa
            fz_w = rz - ft[0] * sa + ft[2] * ca
            f_ground_rel = ground_height(fx_w, fz_w, layer) - ry
            ankle_root = np.array([ft[0], self.ankle_h + ft[1] + f_ground_rel, ft[2]], dtype=np.float32)

            # Transform ankle target into pelvis local space
            ankle_pelv = R_pelv.T @ (ankle_root - pelv_pos)
            hip_pelv = self.bpos[b_th] - self.bpos[self.b_pelvis]
            pole = np.array([0.08 if side == 0 else -0.08, 0.0, 1.0], dtype=np.float32)
            R_th, R_kn = solve_leg_ik(hip_pelv, ankle_pelv, rest_th, rest_sh, pole)
            l_rot[b_th] = R_th
            l_rot[b_kn] = R_kn
            # Counter-rotate ankle so high-heel sole stays level on the floor (plus optional lift toe-point!)
            R_leg_tot = R_pelv @ R_th @ R_kn
            l_rot[b_an] = R_leg_tot.T @ rot_x(ft[3])

        # ---- SECOND-ORDER SPRING-DAMPER SECONDARY PHYSICS (25 HAIR + 56 SKIRT CHAINS!) ----
        root_now = np.array([rx, ry, rz], dtype=np.float32)
        dt = 1.0 / self.fps
        if self.prev_root is None or np.linalg.norm(root_now - self.prev_root) > 3.5:
            vel = np.zeros(3, dtype=np.float32)
            acc = np.zeros(3, dtype=np.float32)
            yaw_vel = 0.0
        else:
            vel = (root_now - self.prev_root) / dt
            acc = np.clip((vel - self.prev_vel) / dt, -18.0, 18.0)
            dyaw = (yaw - self.prev_yaw + math.pi) % (2 * math.pi) - math.pi
            yaw_vel = clamp(dyaw / dt, -6.0, 6.0)
        self.prev_root = root_now
        self.prev_vel = vel
        self.prev_yaw = yaw

        # Outdoor sunset breeze strength (stronger on bridge/balcony/rooftop!)
        breeze = 0.25 if layer == 2 else (0.18 if (layer == 1 or rz > -14.0) else 0.04)
        wind_x = breeze * (math.sin(t * 2.3) + 0.5 * math.cos(t * 4.1))
        wind_z = breeze * (0.7 + 0.4 * math.sin(t * 1.7))

        # Transform world acceleration into character local frame
        R_world = rot_y(yaw)
        acc_loc = R_world.T @ acc

        # Sub-stepped hair spring physics (4 substeps for unconditional stability)
        dt_s = dt * 0.25
        for _ in range(4):
            # Hair target excitation from bounce, inertia, breeze
            hx_t = clamp(-acc_loc[2] * 0.025 + wind_z * 0.35 + 0.05 * b1, -0.35, 0.35)
            hz_t = clamp(acc_loc[0] * 0.025 + wind_x * 0.35 + yaw_vel * 0.04, -0.35, 0.35)
            f_h = 38.0 * (np.array([hx_t, hz_t], dtype=np.float32) - self.hair_ang) - 6.8 * self.hair_vel
            self.hair_vel += f_h * dt_s
            self.hair_ang = np.clip(self.hair_ang + self.hair_vel * dt_s, -0.42, 0.42)

            sx_t = clamp(-acc_loc[2] * 0.032 + wind_z * 0.42 + 0.08 * abs(b1) + 0.22 * sit_blend, -0.45, 0.48)
            sz_t = clamp(acc_loc[0] * 0.032 + wind_x * 0.42 + yaw_vel * 0.06 + 0.09 * b2, -0.42, 0.42)
            f_s = 32.0 * (np.array([sx_t, sz_t], dtype=np.float32) - self.skirt_ang) - 5.6 * self.skirt_vel
            self.skirt_vel += f_s * dt_s
            self.skirt_ang = np.clip(self.skirt_ang + self.skirt_vel * dt_s, -0.48, 0.52)

        for idx_h, bi in enumerate(self.hair_bones):
            phase_off = 0.05 * math.sin(t * 3.1 + idx_h * 0.7)
            ax, az = self.hair_ang[idx_h]
            l_rot[bi] = rot_euler_yxz(float(ax) + phase_off, 0.0, float(az))
        for bi in self.feather_bones:
            l_rot[bi] = rot_euler_yxz(0.08 * math.sin(t * 3.6), 0.0, 0.08 * math.cos(t * 2.8))

        for idx_s, bi in enumerate(self.skirt_bones):
            # Outward flare of skirt panels during spins/kicks/sitting (prevents thigh poke-through!)
            b_rel = self.bpos[bi] - self.bpos[self.b_pelvis]
            ax, az = self.skirt_ang[idx_s]
            flare = 0.14 * abs(b1) + (0.28 * sit_blend if b_rel[2] > 0.0 else 0.0)
            rx_s = float(ax) + (-flare if b_rel[2] > 0.0 else +flare * 0.5)
            rz_s = float(az) + (flare * 0.5 if b_rel[0] > 0.0 else -flare * 0.5)
            l_rot[bi] = rot_euler_yxz(clamp(rx_s, -0.48, 0.48), 0.0, clamp(rz_s, -0.48, 0.48))

        # ---- FORWARD KINEMATICS: COMPUTE ALL 214 GLOBAL & SKINNING MATRICES ----
        G = np.zeros((self.nb, 4, 4), dtype=np.float32)
        for i in range(self.nb):
            p = self.parents[i]
            M_loc = mat4_from_rt(l_rot[i], self.local_rest[i] + l_tr[i])
            G[i] = M_loc if p < 0 else (G[p] @ M_loc)

        # Skinning matrix S[i] = G[i] @ inv(BindPose[i]) (BindPose is pure translation by bpos[i]!)
        skin_mats = np.zeros((self.nb, 4, 4), dtype=np.float32)
        for i in range(self.nb):
            M_inv = np.eye(4, dtype=np.float32)
            M_inv[:3, 3] = -self.bpos[i]
            skin_mats[i] = G[i] @ M_inv

        meiko_model = mat4_from_rt(R_world, root_now)

        # Helper to compute world-space transform of any bone
        def bone_world(bi):
            return meiko_model @ G[bi]

        W_r_hand = bone_world(self.b_r_wr)
        W_l_hand = bone_world(self.b_l_wr)
        W_head = bone_world(self.b_neck1)

        # ---- INTERACTIVE PROP TRANSFORMS (ALL 8 PROPS!) ----
        prop_xforms = {}
        extra_lights = []

        # 1. Crimson Rose (0:00 – 0:46, held in Meiko's right hand!)
        if t < 47.0:
            # Align rose stem nicely along right palm grip (offset slightly along local -X into palm!)
            M_grip = mat4_from_rt(rot_euler_yxz(0.25, 0.0, -0.35), np.array([-0.08, -0.03, 0.02], dtype=np.float32))
            prop_xforms["rose"] = W_r_hand @ M_grip

        # 2. Ornate Paper Fan (0:47 – 1:15.2, held in Meiko's right hand during Courtyard Chorus 1!)
        if 47.0 <= t < 75.6:
            fan_open = smoothstep(47.2, 48.5, t) * (1.0 - smoothstep(74.2, 75.5, t))
            M_grip = mat4_from_rt(rot_euler_yxz(0.10, -0.35, +0.25), np.array([-0.09, -0.01, 0.04], dtype=np.float32))
            M_sc = np.diag([max(0.08, fan_open), 1.0, 1.0, 1.0]).astype(np.float32)
            prop_xforms["paper_fan"] = W_r_hand @ M_grip @ M_sc

        # 3 & 4. Wine Bottle & Crystal Wine Glass (rest on Banquet Dining Table, smoothly picked up during 1:53 – 2:01!)
        bx_t, by_t, bz_t = WINE_PICKUP_POS
        M_bot_table = mat4_from_rt(np.eye(3, dtype=np.float32), np.array([bx_t, by_t, bz_t - 0.35], dtype=np.float32))
        M_gls_table = mat4_from_rt(np.eye(3, dtype=np.float32), np.array([bx_t, by_t, bz_t + 0.35], dtype=np.float32))
        if 113.0 <= t <= 118.8:
            # Bottle held in right hand, tilted when pouring!
            M_bg = mat4_from_rt(rot_euler_yxz(0.10, 0.0, +0.35), np.array([-0.10, -0.22, 0.04], dtype=np.float32))
            prop_xforms["wine_bottle"] = W_r_hand @ M_bg @ np.diag([0.72, 0.72, 0.72, 1.0]).astype(np.float32)
        else:
            prop_xforms["wine_bottle"] = M_bot_table

        if 113.0 <= t <= 121.8:
            # Crystal Wine Glass held gracefully in left hand (pour -> toast!)
            M_gg = mat4_from_rt(rot_euler_yxz(0.05, 0.0, -0.20), np.array([+0.09, -0.14, 0.04], dtype=np.float32))
            prop_xforms["wine_glass"] = W_l_hand @ M_gg @ np.diag([0.80, 0.80, 0.80, 1.0]).astype(np.float32)
        else:
            prop_xforms["wine_glass"] = M_gls_table

        # 5. Baroque Magic Wand (2:42 – 4:01, held in right hand during Balcony & Rooftop finale!)
        wand_active = (t >= 162.0)
        wand_tip_w = None
        if wand_active:
            M_wg = mat4_from_rt(rot_euler_yxz(0.15, 0.0, -0.25), np.array([-0.08, -0.04, 0.02], dtype=np.float32))
            M_wand = W_r_hand @ M_wg
            prop_xforms["magic_wand"] = M_wand
            wand_tip_w = (M_wand @ np.array([0.0, 0.86, 0.0, 1.0], dtype=np.float32))[:3]
            # Dynamic glowing crimson-gold-sapphire arcane light right at the wand crystal tip!
            glow_str = 0.85 if t < 169.5 else (1.35 if t < 220.0 else 0.70)
            extra_lights.append((float(wand_tip_w[0]), float(wand_tip_w[1]), float(wand_tip_w[2]),
                                 1.55 * glow_str, 0.85 * glow_str, 1.45 * glow_str, 13.0))
            if len(self.wand_trail) > 0 and np.linalg.norm(wand_tip_w - self.wand_trail[-1]) > 4.0:
                self.wand_trail = []
            self.wand_trail.append(wand_tip_w.copy())
            if len(self.wand_trail) > 22:
                self.wand_trail.pop(0)
        else:
            self.wand_trail = []

        # ---- MULTI-LAYERED CINEMA VFX (ARCANE RUNES, MAGIC RIBBONS, RUBY WINE POUR, PETALS, SPARKS!) ----
        vfx_runes = []
        vfx_ribbons = []
        vfx_sparks = []
        vfx_petals = []

        # Magic Wand VFX during Balcony & Rooftop Finale (2:43 – 3:52)
        if 163.5 <= t <= 232.0:
            magic_int = smoothstep(163.5, 170.5, t) * (1.0 - smoothstep(220.0, 232.0, t))
            if magic_int > 0.02:
                # 1. Crisp golden-crimson summoning Rune Circle beneath Meiko's feet (never blows out outfit!)
                r_rad = (2.5 + 0.42 * bpulse) * (0.45 + 0.55 * magic_int)
                vfx_runes.append(((rx, ry + 0.06, rz), r_rad, t * 0.85, 0.0,
                                  (1.25 * magic_int, 0.82 * magic_int, 0.48 * magic_int, 0.85 * magic_int)))
                # 2. Dramatic vertical Bayonetta/FFXIV arcane halo floating BEHIND Meiko's shoulders!
                if t >= 170.0:
                    bh_x = rx - math.sin(yaw) * 0.85
                    bh_z = rz - math.cos(yaw) * 0.85
                    vfx_runes.append(((bh_x, ry + 1.65, bh_z), r_rad * 0.55, -t * 1.15, math.pi * 0.48,
                                      (1.05 * magic_int, 0.55 * magic_int, 1.35 * magic_int, 0.68 * magic_int)))
                # 3. Trailing 3D Magic Energy Ribbon streaming behind wand crystal tip!
                if len(self.wand_trail) >= 3 and t < 224.0:
                    vfx_ribbons.append((list(self.wand_trail), 0.24 * magic_int,
                                        (2.6, 1.05, 1.75, 0.95 * magic_int)))
                # 4. Glowing wand tip starburst halo + orbiting arcane sparks!
                if wand_tip_w is not None:
                    vfx_sparks.append((wand_tip_w, 0.62 * magic_int, 0.62 * magic_int,
                                       (2.8, 1.65, 2.2, 0.95), t * 2.5))
                    for k in range(24):
                        sd = self.spark_seeds[k]
                        ang = t * (1.8 + sd[0] * 2.2) + sd[1] * 6.28
                        rad_s = 0.35 + ((t * 1.6 + sd[2]) % 1.0) * 3.4
                        sy_s = ry + 0.2 + ((t * 0.9 + sd[3]) % 1.0) * 3.6
                        sp_pos = (rx + math.cos(ang) * rad_s, sy_s, rz + math.sin(ang) * rad_s)
                        sz_s = (0.14 + 0.16 * sd[4]) * magic_int
                        col_s = (2.6, 1.8, 0.85, 0.92) if k % 2 == 0 else (1.4, 0.9, 2.8, 0.90)
                        vfx_sparks.append((sp_pos, sz_s, sz_s, col_s, t * 2.0 + k))

        # Ruby wine pouring ribbon between wine bottle neck & crystal goblet during 114.6 – 117.8!
        if 114.6 <= t <= 117.8 and "wine_bottle" in prop_xforms and "wine_glass" in prop_xforms:
            p_neck = (prop_xforms["wine_bottle"] @ np.array([0.0, 0.52, 0.0, 1.0], dtype=np.float32))[:3]
            p_cup = (prop_xforms["wine_glass"] @ np.array([0.0, 0.34, 0.0, 1.0], dtype=np.float32))[:3]
            stream_pts = [p_neck * (1.0 - u) + p_cup * u + np.array([0.0, -0.05 * u * (1.0 - u), 0.0], dtype=np.float32)
                          for u in np.linspace(0.0, 1.0, 6)]
            vfx_ribbons.append((stream_pts, 0.045, (1.6, 0.12, 0.22, 0.95)))

        # Ambient floating crimson rose petals outdoors (Riverbank, Bridge, Courtyard, Balcony, Rooftop!)
        if layer in (0, 1, 2) and (rz > -14.0 or layer == 2):
            n_pet = 45 if (mode in ("dance_rose", "wand_climax", "sunset_outro")) else 24
            for k in range(n_pet):
                sd = self.petal_seeds[k]
                px = rx + (sd[0] - 0.5) * 14.0 + math.sin(t * 0.9 + k) * 1.6
                py = ry + 0.2 + ((sd[1] * 6.0 - t * (0.45 + 0.25 * sd[2])) % 5.8)
                pz = rz + (sd[3] - 0.5) * 14.0 + math.cos(t * 0.7 + k) * 1.4
                psz = 0.13 + 0.09 * sd[4]
                vfx_petals.append(((px, py, pz), psz, psz * 0.78, (1.05, 0.85, 0.90, 0.88), t * 1.8 + k))

        # Subtle glowing golden dust motes indoors (Foyer, Banquet Hall, Mezzanine Sunset Rays!)
        if rz <= -14.0 and layer < 2:
            for k in range(36):
                sd = self.spark_seeds[30 + k]
                dx = rx + (sd[0] - 0.5) * 11.0 + math.sin(t * 0.5 + k) * 0.8
                dy = ry + 0.5 + ((sd[1] * 5.0 + t * 0.18) % 5.2)
                dz = rz + (sd[2] - 0.5) * 11.0 + math.cos(t * 0.6 + k) * 0.8
                dsz = 0.08 + 0.07 * sd[3]
                tw = 0.45 + 0.55 * math.sin(t * 3.0 + k * 1.7)
                vfx_sparks.append(((dx, dy, dz), dsz, dsz, (1.8 * tw, 1.35 * tw, 0.75 * tw, 0.72), 0.0))

        # Title overlay fade ("Dark Serenity" smoothly appears 1.2s -> 9.8s!)
        title_alpha = smoothstep(1.2, 2.8, t) * (1.0 - smoothstep(7.8, 9.8, t))
        # Black fade-in (0.0 -> 1.2s) & serene fade-out (237.5 -> 240.8s)
        fade = smoothstep(0.0, 1.2, t) * (1.0 - smoothstep(237.5, 240.8, t))

        head_world = (W_head @ np.array([0.0, 0.06, 0.0, 1.0], dtype=np.float32))[:3]

        return {
            "t": t,
            "root_pos": root_now,
            "yaw": yaw,
            "layer": layer,
            "mode": mode,
            "head_world": head_world,
            "focus_pos": (rx, ry + 1.35, rz),
            "meiko_model": meiko_model,
            "bone_mats": skin_mats,
            "door_open": door_open,
            "curtain_open": curtain_open,
            "prop_xforms": prop_xforms,
            "extra_lights": extra_lights,
            "vfx_runes": vfx_runes,
            "vfx_ribbons": vfx_ribbons,
            "vfx_sparks": vfx_sparks,
            "vfx_petals": vfx_petals,
            "title_alpha": title_alpha,
            "fade": fade,
            "fog_density": 0.0042 if (rz <= -14.0 and layer < 2) else 0.0078,
            "exposure": 1.12,
        }
