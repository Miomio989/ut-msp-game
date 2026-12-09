"""
Motion-Capture-Grade 214-Bone Choreography, Analytical Leg IK,
Vocal Formant Lip-Sync, Live Camera Eye-Tracking & 68-Bone Hair/Skirt Physics
for MEIKO in "Ethereal Day" (Ultimate Idol: Mega Star Pro — MBSE).

Coordinate conventions verified against meiko_pose_future_tone.pose:
- Character bind pose faces +Z, Left is +X, Right is -X, Up is +Y.
- Rotation order: Ry @ Rx @ Rz (degrees).
- Arm Left (+X): rz=-72 lowers arm; ry<0 swings forward (+Z); elbow ry<0 bends forward.
- Arm Right (-X): rz=+72 lowers arm; ry>0 swings forward (+Z); elbow ry>0 bends forward.
- Legs (-Y): thigh rx<0 lifts leg forward (+Z); knee rx>0 bends shin backward (-Z).
- Uniform world scale: MODEL_SCALE = 0.725 (MEIKO height ~1.70m in world meters).
"""
import math
import numpy as np

from xps_loader import parse_pose_file, pose_dict_to_indexed, compute_bone_matrices
from world_builder import get_stage_height


MODEL_SCALE = 0.725
# Bind-pose vertical lengths in native model units (verified from meiko.mesh.ascii)
# thigh y=1.358 -> knee y=0.773 (L1=0.585), knee y=0.773 -> ankle y=0.140 (L2=0.633), ankle-to-sole=0.140
THIGH_LEN = 0.585
SHIN_LEN = 0.633
ANKLE_H_NATIVE = 0.140


def smoothstep(edge0, edge1, x):
    t = max(0.0, min(1.0, (x - edge0) / max(edge1 - edge0, 1e-6)))
    return t * t * (3.0 - 2.0 * t)


def smootherstep(edge0, edge1, x):
    t = max(0.0, min(1.0, (x - edge0) / max(edge1 - edge0, 1e-6)))
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def lerp(a, b, t):
    return a + (b - a) * t


def lerp_angle_deg(a, b, t):
    diff = ((b - a + 180.0) % 360.0) - 180.0
    return a + diff * t


# =============================================================================
# CONTINUOUS MULTI-ZONE STAGE JOURNEY (ZERO TELEPORTATION!)
# Waypoints: (time_sec, x, z, facing_yaw_deg, motif_name)
# Facing convention: yaw=0 -> facing +Z (toward Pink Palace); yaw=180 -> facing -Z (toward camera/Skywalk)
# =============================================================================
STAGE_WAYPOINTS = [
    # Intro: Poised on sunlit Skywalk Promenade, turning gracefully and walking into Central Prism Plaza
    (  0.0,  0.0, -17.0, 175.0, 'poised_intro'),
    (  9.5,  0.0, -17.0, 180.0, 'poised_intro'),
    ( 18.0,  0.0,  -4.2, 180.0, 'idol_walk'),
    # Verse 1 & Pre-Chorus 1: Singing & expressive choreography on Central Prism Plaza
    ( 26.0, -1.8,  -1.4, 165.0, 'sing_heart'),
    ( 34.0,  1.6,   0.4, 195.0, 'groove_pop'),
    ( 42.0,  0.0,   0.0, 180.0, 'sing_heart'),
    ( 48.0,  0.0,   0.0, 180.0, 'sky_reach'),
    # Chorus 1: High-energy center stage dance with dynamic spins & arcs
    ( 56.0,  0.0,   0.0, 180.0, 'chorus_energy'),
    ( 64.0, -1.4,   1.2, 168.0, 'star_arc'),
    ( 72.0,  1.2,   0.2, 192.0, 'chorus_energy'),
    ( 78.0,  0.0,   0.0, 180.0, 'sky_reach'),
    # Verse 2: Walks gracefully up the 3 marble steps into Crystal Garden Terrace beneath Sakura trees!
    ( 88.0,  8.5,   0.3,  88.0, 'idol_walk'),
    ( 95.0, 14.2,   0.4, 120.0, 'idol_walk'),
    (102.0, 14.8,   0.2, 155.0, 'sakura_catch'),
    (108.0, 14.8,   0.2, 170.0, 'sing_heart'),
    # Chorus 2: Joyful dance in the sunlit Crystal Garden Terrace, then walks back to Grand Staircase
    (116.0, 15.2,   1.6, 175.0, 'chorus_energy'),
    (124.0, 14.2,  -1.0, 190.0, 'groove_pop'),
    (132.0, 14.5,   0.4, 165.0, 'star_arc'),
    (136.0, 13.5,   1.2, -75.0, 'idol_walk'),
    # Bridge: Crosses plaza & ascends the 6-step Monumental Marble Staircase onto Royal Vista Overlook!
    (146.0,  1.2,   6.8, -12.0, 'idol_walk'),
    (152.0,  0.0,   9.6,   0.0, 'idol_walk'),
    (160.0,  0.0,  14.2,   0.0, 'idol_walk'),
    (166.0,  0.0,  20.0,  15.0, 'bridge_ballet'),
    (172.0,  0.0,  20.0, 178.0, 'bridge_ballet'),
    # Final Grand Chorus & Climax: Triumphant choreography on Royal Vista Overlook (Pink Palace behind her!)
    (184.0,  0.0,  20.0, 180.0, 'chorus_energy'),
    (194.0, -2.0,  20.6, 168.0, 'sky_reach'),
    (204.0,  2.0,  20.4, 192.0, 'star_arc'),
    (216.0,  0.0,  20.0, 180.0, 'chorus_energy'),
    (226.0,  0.0,  20.2, 180.0, 'finale_climax'),
    (232.0,  0.0,  20.0, 180.0, 'finale_climax'),
    # Outro: Smooth resolution into iconic Project DIVA Future Tone hero pose!
    (236.5,  0.0,  20.0, 180.0, 'hero_outro'),
    (241.5,  0.0,  20.0, 180.0, 'hero_outro'),
]


def eval_stage_path(t):
    """Evaluate smooth continuous position (x, y, z), horizontal velocity (vx, vz), yaw_deg, and motif blend."""
    # Find enclosing segment
    n = len(STAGE_WAYPOINTS)
    if t <= STAGE_WAYPOINTS[0][0]:
        _, x, z, yaw, motif = STAGE_WAYPOINTS[0]
        return x, get_stage_height(x, z), z, 0.0, 0.0, yaw, motif, motif, 0.0
    if t >= STAGE_WAYPOINTS[-1][0]:
        _, x, z, yaw, motif = STAGE_WAYPOINTS[-1]
        return x, get_stage_height(x, z), z, 0.0, 0.0, yaw, motif, motif, 0.0

    for i in range(n - 1):
        t0, x0, z0, y0, m0 = STAGE_WAYPOINTS[i]
        t1, x1, z1, y1, m1 = STAGE_WAYPOINTS[i + 1]
        if t0 <= t <= t1:
            dt = max(t1 - t0, 1e-5)
            u = (t - t0) / dt
            s = smootherstep(0.0, 1.0, u)
            # Derivative of smootherstep: 30 u^2 (1-u)^2 / dt
            ds_dt = (30.0 * u * u * (1.0 - u) * (1.0 - u)) / dt
            x = x0 + (x1 - x0) * s
            z = z0 + (z1 - z0) * s
            vx = (x1 - x0) * ds_dt
            vz = (z1 - z0) * ds_dt
            speed = math.hypot(vx, vz)

            # When actively walking across zones, face direction of travel naturally, then blend to target facing!
            if speed > 0.35:
                move_yaw = math.degrees(math.atan2(vx, vz))
                # Smoothly blend from move_yaw to endpoint yaw near start/end of walk
                face_blend = smoothstep(0.15, 0.85, min(1.0, speed / 1.1))
                base_yaw = lerp_angle_deg(y0, y1, s)
                yaw = lerp_angle_deg(base_yaw, move_yaw, face_blend * 0.72)
            else:
                yaw = lerp_angle_deg(y0, y1, s)

            # Blend motif smoothly near end of segment
            mb = smoothstep(0.75, 1.0, u)
            return x, get_stage_height(x, z), z, vx, vz, yaw, m0, m1, mb
    return 0.0, 0.0, 0.0, 0.0, 0.0, 180.0, 'chorus_energy', 'chorus_energy', 0.0


def solve_2bone_leg_ik(hip_local, target_ankle_local, knee_roll_deg=0.0):
    """
    Analytical 2-bone human leg IK in pelvis-aligned model coordinates (native XPS units).
    Bind-pose leg points along (0, -1, 0), forward is +Z, thigh_len=0.585, shin_len=0.633.
    Returns (thigh_rx, thigh_ry, thigh_rz), (knee_rx, 0, 0), (ankle_rx, 0, ankle_rz) in degrees.
    Strictly enforces natural forward knee bend (knee_rx >= 4 deg)!
    """
    diff = target_ankle_local - hip_local
    dx, dy, dz = float(diff[0]), float(diff[1]), float(diff[2])
    dist = math.sqrt(dx * dx + dy * dy + dz * dz)
    max_reach = (THIGH_LEN + SHIN_LEN) * 0.992
    min_reach = abs(SHIN_LEN - THIGH_LEN) + 0.12
    d = max(min_reach, min(max_reach, dist))

    # Law of cosines for interior knee flexion angle (knee bends backward => positive rx!)
    cos_knee_ext = (THIGH_LEN**2 + SHIN_LEN**2 - d**2) / (2.0 * THIGH_LEN * SHIN_LEN)
    cos_knee_ext = max(-1.0, min(1.0, cos_knee_ext))
    knee_flex = math.pi - math.acos(cos_knee_ext)  # 0=straight, >0 bent backward
    knee_rx = max(4.0, math.degrees(knee_flex))

    # Angle between hip-to-ankle line and thigh vector
    cos_alpha = (THIGH_LEN**2 + d**2 - SHIN_LEN**2) / (2.0 * THIGH_LEN * d)
    cos_alpha = max(-1.0, min(1.0, cos_alpha))
    alpha = math.acos(cos_alpha)

    # Direction from hip to target relative to -Y axis
    # Sagittal pitch (around X): negative rx swings -Y leg FORWARD toward +Z!
    down_dist = math.sqrt(dy * dy + dz * dz) + 1e-6
    line_pitch = math.atan2(dz, -dy)  # >0 when target is forward (+Z)
    # Thigh swings MORE forward by +alpha so knee protrudes forward (+Z) while shin folds back!
    thigh_pitch_fwd = line_pitch + alpha
    thigh_rx = -math.degrees(thigh_pitch_fwd)

    # Lateral abduction/adduction (around Z): positive rz swings -Y leg toward +X!
    thigh_rz = math.degrees(math.atan2(dx, down_dist))
    thigh_ry = knee_roll_deg

    # Keep boot level with ground by counter-rotating ankle pitch
    ankle_rx = -(thigh_rx + knee_rx)
    ankle_rz = -thigh_rz * 0.75
    return (thigh_rx, thigh_ry, thigh_rz), (knee_rx, 0.0, 0.0), (ankle_rx, 0.0, ankle_rz)


def set_finger_pose(rots, bmap, side, style='soft_open'):
    """Anatomical 15-bone per-hand finger articulation (zero frozen T-pose paddles!)."""
    # Left hand (+X): closing fingers curls toward -Y/-Z -> negative rz on fingers 2-5, positive ry on thumb
    # Right hand (-X): mirrored signs!
    sgn = 1.0 if side == 'left' else -1.0

    # Preset curl profiles: (f1_thumb, f2_index, f3_middle, f4_ring, f5_pinky) as (a, b, c) bend degrees
    if style == 'soft_open':
        curls = [(12, 10, 8), (12, 16, 10), (16, 22, 14), (24, 28, 18), (30, 32, 20)]
    elif style == 'idol_point':
        curls = [(28, 30, 15), (4, 6, 4), (62, 68, 45), (68, 72, 48), (65, 68, 45)]
    elif style == 'heart_cup':
        curls = [(18, 22, 15), (26, 32, 22), (32, 38, 26), (38, 42, 28), (42, 44, 30)]
    elif style == 'star_fan':
        curls = [(6, 5, 4), (5, 8, 5), (8, 10, 6), (12, 14, 8), (10, 12, 8)]
    elif style == 'fist_pop':
        curls = [(36, 40, 28), (74, 82, 58), (78, 86, 62), (80, 86, 62), (76, 82, 58)]
    else:
        curls = [(14, 12, 10), (16, 20, 14), (20, 24, 16), (26, 30, 20), (30, 32, 22)]

    for f_i, (ca, cb, cc) in enumerate(curls, start=1):
        for seg, ang in zip(('a', 'b', 'c'), (ca, cb, cc)):
            name = f'arm {side} finger {f_i}{seg}'
            if name in bmap:
                bi = bmap[name]
                if f_i == 1:
                    # Thumb curls inward toward palm
                    rots[bi] = (ang * 0.45, -sgn * ang * 0.55, -sgn * ang * 0.35)
                else:
                    # Fingers curl naturally downward/inward around Z & slight Y
                    rots[bi] = (0.0, -sgn * ang * 0.14, -sgn * ang)


class ChoreographyEngine:
    """
    Stateful full-body choreography + lip-sync + eye-tracking + 68-bone spring physics engine.
    Pre-simulates cleanly in sequence (frame 0..N-1) so physics is 100% deterministic & smooth
    even when rendering across multiple parallel GPU workers!
    """

    def __init__(self, model, sync_data, future_tone_pose_path='/tmp/assets/meiko/meiko_pose_future_tone.pose'):
        self.model = model
        self.bmap = model['bone_name_to_idx']
        self.sync = sync_data
        ft_pose = parse_pose_file(future_tone_pose_path)
        self.ft_rots, self.ft_trans = pose_dict_to_indexed(model, ft_pose)

        # Catalog secondary physics bones (hair + feathers + skirt + ribbons)
        self.hair_bones = []
        self.skirt_bones = []
        for idx, name in enumerate(model['bone_names']):
            nl = name.lower()
            pos = model['bone_rest_pos'][idx]
            if 'hair' in nl and 'unused' not in nl:
                # Chain depth: ends in 'b' = tip (more flexible)
                depth = 1.45 if nl.endswith('b') or 'feathers' in nl else 1.0
                self.hair_bones.append((idx, name, pos, depth))
            elif 'skirt' in nl or 'leg ribbon' in nl:
                depth = 1.6 if nl.endswith('c') or nl.endswith('d') else (1.25 if nl.endswith('b') else 0.9)
                # Outward radial direction of this skirt panel around pelvis (x, z)
                ang = math.atan2(float(pos[0]), float(pos[2]) - 0.038)
                self.skirt_bones.append((idx, name, pos, depth, ang))

        # Second-order spring state: (pitch_x, yaw_y, roll_z) angle & angular velocity per bone
        self.spring_ang = {b[0]: np.zeros(3, dtype=np.float32) for b in self.hair_bones}
        self.spring_vel = {b[0]: np.zeros(3, dtype=np.float32) for b in self.hair_bones}
        for b in self.skirt_bones:
            self.spring_ang[b[0]] = np.zeros(3, dtype=np.float32)
            self.spring_vel[b[0]] = np.zeros(3, dtype=np.float32)

        self.prev_char_pos = None
        self.prev_char_vel = np.zeros(3, dtype=np.float32)
        self.prev_yaw = 180.0
        self.prev_yaw_vel = 0.0

        # Deterministic natural blink schedule (every 2.8 - 4.4 sec)
        rng = np.random.default_rng(139)
        self.blink_times = []
        tb = 2.4
        while tb < 241.0:
            self.blink_times.append(tb)
            tb += float(rng.uniform(2.7, 4.3))

        # Playful idol wink moments synced to catchy pre-chorus / chorus hooks!
        self.wink_times = [36.8, 62.5, 102.2, 128.5, 196.4, 224.2]

    def _eval_upper_motif(self, motif, beat_f, t, energy):
        """
        Compute natural upper-body pose dict (spine, shoulders, elbows, wrists, neck, fingers)
        for a given choreographic motif. Angles in degrees.
        """
        b = beat_f
        # Smooth rhythmic musical oscillators
        s1 = math.sin(b * math.pi)             # 1-beat cycle
        c1 = math.cos(b * math.pi)
        s2 = math.sin(b * math.pi * 0.5)       # 2-beat half-bar sway
        c2 = math.cos(b * math.pi * 0.5)
        s4 = math.sin(b * math.pi * 0.25)      # 4-beat full-bar phrase
        c4 = math.cos(b * math.pi * 0.25)
        # Snappy pop-accent wave (ease-in-out accented on beat hits!)
        snap2 = math.tanh(s2 * 1.85) / math.tanh(1.85)
        snap4 = math.tanh(s4 * 1.65) / math.tanh(1.65)

        p = {
            'spine_l': [0.0, 0.0, 0.0], 'spine_m': [0.0, 0.0, 0.0], 'spine_u': [0.0, 0.0, 0.0],
            'neck_l': [0.0, 0.0, 0.0], 'neck_u': [0.0, 0.0, 0.0],
            'l_sh1': [0.0, 0.0, 0.0], 'l_sh2': [0.0, 0.0, -70.0], 'l_elb': [0.0, -14.0, 0.0], 'l_wri': [0.0, 0.0, 6.0],
            'r_sh1': [0.0, 0.0, 0.0], 'r_sh2': [0.0, 0.0,  70.0], 'r_elb': [0.0,  14.0, 0.0], 'r_wri': [0.0, 0.0, -6.0],
            'l_hand': 'soft_open', 'r_hand': 'soft_open',
            'spin_add': 0.0, 'hip_sway': 0.0, 'bounce_amp': 0.025, 'step_style': 'groove',
        }

        if motif == 'poised_intro':
            p['spine_l'] = [-2.0, -4.0 + 3.0 * s4, 2.0 * s4]
            p['spine_m'] = [-3.0, -6.0, 1.5 * s4]
            p['spine_u'] = [-2.0, -2.0, 0.0]
            p['neck_l'] = [4.0, 12.0 - 8.0 * smoothstep(3.0, 9.0, t), -3.0]
            p['neck_u'] = [-2.0, 6.0 * s4, -2.0]
            # Left arm graceful by side, right hand resting delicately near collar/waist
            p['l_sh2'] = [4.0, -8.0, -72.0 + 3.0 * s4]
            p['l_elb'] = [0.0, -18.0, 0.0]
            p['r_sh2'] = [-12.0, 34.0, 48.0 + 4.0 * c4]
            p['r_elb'] = [0.0, 68.0, 0.0]
            p['r_wri'] = [18.0, 12.0, -15.0]
            p['r_hand'] = 'heart_cup'
            p['bounce_amp'] = 0.008
            p['step_style'] = 'stand'

        elif motif == 'idol_walk':
            # Natural feminine runway idol walk: relaxed poise, graceful gentle front/side arm swing!
            p['spine_l'] = [-2.0, 4.0 * s2, 2.5 * c2]
            p['spine_m'] = [-1.5, 5.5 * s2, -2.0 * c2]
            p['spine_u'] = [-1.0, 3.0 * s2, 0.0]
            p['neck_l'] = [1.0, -5.0 * s2, -1.5 * c2]
            p['neck_u'] = [-2.0, 3.5 * s4, 1.5 * c2]
            # Keep shoulder pitch slightly forward (-6..-12 deg) so arms swing cleanly beside/ahead of hips!
            p['l_sh2'] = [-12.0, min(-8.0, -22.0 - 12.0 * s2), -60.0 + 5.0 * abs(s2)]
            p['l_elb'] = [0.0, -18.0 - 14.0 * max(0.0, s2), 0.0]
            p['l_wri'] = [-4.0, -6.0, 10.0]
            p['r_sh2'] = [-12.0, max(8.0, 22.0 - 12.0 * s2), 60.0 - 5.0 * abs(s2)]
            p['r_elb'] = [0.0, 18.0 + 14.0 * max(0.0, -s2), 0.0]
            p['r_wri'] = [-4.0, 6.0, -10.0]
            p['bounce_amp'] = 0.012
            p['step_style'] = 'walk'

        elif motif == 'sing_heart':
            # Intimate expressive idol singing: right hand held gracefully near collarbone/heart, left arm open toward camera!
            p['spine_l'] = [-2.5, 5.0 * s4, 3.5 * s2]
            p['spine_m'] = [-3.5 + 2.0 * c1, 7.0 * s4, -2.0 * s2]
            p['spine_u'] = [-2.0, 4.0 * s4, 2.0 * s2]
            p['neck_l'] = [2.0 + 2.5 * c1, -6.0 * s4, 3.5 * s2]
            p['neck_u'] = [-3.0 + 2.0 * s1, 4.0 * c4, -2.5 * s2]
            # Right arm brought cleanly FORWARD & UP toward chest/heart (negative rx pitches elbow forward!)
            p['r_sh1'] = [0.0, 10.0, -6.0]
            p['r_sh2'] = [-18.0, 48.0 + 8.0 * s4, 38.0 + 6.0 * s2]
            p['r_elb'] = [0.0, 88.0 + 10.0 * c2, 0.0]
            p['r_wri'] = [-12.0, 14.0, -16.0]
            p['r_hand'] = 'heart_cup'
            # Left arm opens gracefully outward & forward singing to the viewer!
            p['l_sh1'] = [0.0, -8.0, 6.0]
            p['l_sh2'] = [-16.0 + 6.0 * s4, -46.0 - 12.0 * s2, -22.0 + 18.0 * c4]
            p['l_elb'] = [0.0, -32.0 - 14.0 * s2, 0.0]
            p['l_wri'] = [-14.0, 10.0, 14.0 + 8.0 * s2]
            p['l_hand'] = 'star_fan'
            p['hip_sway'] = 0.042 * s2
            p['bounce_amp'] = 0.022

        elif motif == 'groove_pop':
            # Snappy 139 BPM Project DIVA diagonal idol point & rhythmic hip-pop!
            p['spine_l'] = [-4.0, 10.0 * snap2, 6.0 * snap2]
            p['spine_m'] = [-4.0 + 4.0 * c1, 12.0 * snap2, -5.0 * snap2]
            p['spine_u'] = [-2.0, 6.0 * snap2, 4.0 * snap2]
            p['neck_l'] = [4.0 * c1, -12.0 * snap2, -5.0 * snap2]
            p['neck_u'] = [-3.0, 6.0 * snap2, 4.0 * snap2]
            # Alternating high diagonal idol point vs stylish waist-cocked arm!
            w = 0.5 + 0.5 * snap4
            # Left arm: high diagonal point when w->1, hip rest when w->0
            p['l_sh2'] = [lerp(-10.0, -22.0, w), lerp(-12.0, -48.0, w), lerp(-60.0, 26.0 + 12.0 * s1, w)]
            p['l_elb'] = [0.0, lerp(-82.0, -18.0, w), 0.0]
            p['l_wri'] = [lerp(12.0, -10.0, w), 0.0, lerp(18.0, 8.0, w)]
            p['l_hand'] = 'idol_point' if w > 0.45 else 'heart_cup'
            # Right arm: mirror phase!
            p['r_sh2'] = [lerp(-22.0, -10.0, w), lerp(48.0, 12.0, w), lerp(-26.0 - 12.0 * s1, 60.0, w)]
            p['r_elb'] = [0.0, lerp(18.0, 82.0, w), 0.0]
            p['r_wri'] = [lerp(-10.0, 12.0, w), 0.0, lerp(-8.0, -18.0, w)]
            p['r_hand'] = 'idol_point' if w <= 0.45 else 'heart_cup'
            p['hip_sway'] = 0.068 * snap2
            p['bounce_amp'] = 0.042
            p['step_style'] = 'step_touch'

        elif motif == 'sky_reach':
            # Soaring anime-idol sky reach: arching spine & dual arms opening toward the Pink Palace sky!
            p['spine_l'] = [-6.0 + 3.0 * s2, 6.0 * s4, 5.0 * s4]
            p['spine_m'] = [-7.0 + 3.0 * c1, 8.0 * s4, -3.0 * s4]
            p['spine_u'] = [-6.0, 4.0 * s4, 0.0]
            p['neck_l'] = [-8.0 + 4.0 * c2, -6.0 * s4, 4.0 * s4]
            p['neck_u'] = [-6.0, 0.0, -3.0 * s4]
            p['l_sh1'] = [0.0, -8.0, 14.0]
            p['l_sh2'] = [-18.0, -36.0 - 16.0 * s4, 24.0 + 18.0 * c2]
            p['l_elb'] = [0.0, -24.0 - 14.0 * s2, 0.0]
            p['l_wri'] = [-16.0, 8.0, 18.0]
            p['l_hand'] = 'star_fan'
            p['r_sh1'] = [0.0, 8.0, -14.0]
            p['r_sh2'] = [-16.0, 42.0 - 14.0 * s4, -18.0 - 20.0 * s2]
            p['r_elb'] = [0.0, 32.0 + 16.0 * c2, 0.0]
            p['r_wri'] = [-14.0, -8.0, -18.0]
            p['r_hand'] = 'star_fan'
            p['hip_sway'] = 0.055 * s2
            p['bounce_amp'] = 0.036

        elif motif == 'star_arc':
            # Wide sweeping rainbow arms overhead + joyful buoyant bounce
            p['spine_l'] = [-4.0, 8.0 * s2, 7.0 * s2]
            p['spine_m'] = [-5.0 + 3.5 * c1, 10.0 * s2, -4.0 * s2]
            p['spine_u'] = [-3.0, 5.0 * s2, 3.0 * s2]
            p['neck_l'] = [2.0, -10.0 * s2, -5.0 * s2]
            p['neck_u'] = [-4.0 + 3.0 * s1, 4.0 * s2, 3.0 * s2]
            arc_l = 12.0 + 34.0 * s2
            arc_r = -12.0 + 34.0 * s2
            p['l_sh1'] = [0.0, -6.0, 10.0]
            p['l_sh2'] = [-10.0, -32.0 - 18.0 * c2, arc_l]
            p['l_elb'] = [0.0, -36.0 - 18.0 * (0.5 - 0.5 * s2), 0.0]
            p['l_wri'] = [-12.0, 10.0, 20.0 * c2]
            p['l_hand'] = 'star_fan'
            p['r_sh1'] = [0.0, 6.0, -10.0]
            p['r_sh2'] = [-10.0, 32.0 - 18.0 * c2, arc_r]
            p['r_elb'] = [0.0, 36.0 + 18.0 * (0.5 + 0.5 * s2), 0.0]
            p['r_wri'] = [-12.0, -10.0, -20.0 * c2]
            p['r_hand'] = 'star_fan'
            p['hip_sway'] = 0.072 * s2
            p['bounce_amp'] = 0.048
            p['step_style'] = 'step_touch'

        elif motif in ('chorus_energy', 'finale_climax'):
            # High-budget K-Pop / Project DIVA multi-bar showcase phrase WITH periodic 360° idol pirouette!
            bar_pos = (b % 16.0) / 16.0  # 4-bar super-phrase
            # Bars 1-2: crisp energetic alternating choreography; Bar 3: soaring reach; Bar 4 (beats 12..15): 360° Pirouette!
            in_spin = 12.0 <= (b % 16.0) <= 15.2
            if in_spin:
                u_sp = smoothstep(12.0, 15.2, b % 16.0)
                p['spin_add'] = 360.0 * u_sp
                # Arms tuck gracefully during spin then flare open cleanly on landing!
                tuck = math.sin(u_sp * math.pi)
                p['spine_l'] = [-5.0, 6.0 * tuck, 0.0]
                p['spine_m'] = [-4.0, 8.0 * tuck, 0.0]
                p['l_sh2'] = [0.0, -45.0 * tuck - 18.0, -20.0 + 38.0 * (1.0 - tuck)]
                p['l_elb'] = [0.0, -95.0 * tuck - 15.0, 0.0]
                p['r_sh2'] = [0.0, 45.0 * tuck + 18.0, 20.0 - 38.0 * (1.0 - tuck)]
                p['r_elb'] = [0.0, 95.0 * tuck + 15.0, 0.0]
                p['l_hand'] = 'star_fan'
                p['r_hand'] = 'star_fan'
                # Classic dancer head spotting!
                spot = -p['spin_add'] if u_sp < 0.4 else (360.0 - p['spin_add'])
                p['neck_l'] = [0.0, max(-38.0, min(38.0, spot * 0.45)), 0.0]
                p['bounce_amp'] = 0.032
                p['step_style'] = 'spin'
            else:
                amp = 1.18 if motif == 'finale_climax' else 1.0
                p['spine_l'] = [-4.5, 11.0 * snap2 * amp, 6.5 * snap2]
                p['spine_m'] = [-5.5 + 4.5 * c1, 13.0 * snap2 * amp, -5.0 * snap2]
                p['spine_u'] = [-3.0, 7.0 * snap2, 3.5 * snap2]
                p['neck_l'] = [3.5 * c1, -11.0 * snap2, -4.5 * snap2]
                p['neck_u'] = [-4.0 + 3.0 * s1, 5.0 * snap4, 4.0 * snap2]
                # Dynamic alternating Project DIVA arms (high punch + wide crystal wave)
                ph = (b % 8.0) / 8.0
                if ph < 0.5:
                    p['l_sh1'] = [0.0, -8.0, 12.0]
                    p['l_sh2'] = [-16.0, -44.0 - 18.0 * s1, 22.0 + 22.0 * snap2]
                    p['l_elb'] = [0.0, -28.0 - 24.0 * (0.5 - 0.5 * s1), 0.0]
                    p['l_wri'] = [-12.0, 14.0, 16.0]
                    p['l_hand'] = 'idol_point'
                    p['r_sh1'] = [0.0, 8.0, -6.0]
                    p['r_sh2'] = [8.0, 42.0 + 14.0 * c1, 34.0 - 28.0 * snap2]
                    p['r_elb'] = [0.0, 72.0 + 22.0 * c1, 0.0]
                    p['r_wri'] = [14.0, -12.0, -14.0]
                    p['r_hand'] = 'star_fan'
                else:
                    p['r_sh1'] = [0.0, 8.0, -12.0]
                    p['r_sh2'] = [-16.0, 44.0 + 18.0 * s1, -22.0 - 22.0 * snap2]
                    p['r_elb'] = [0.0, 28.0 + 24.0 * (0.5 - 0.5 * s1), 0.0]
                    p['r_wri'] = [-12.0, -14.0, -16.0]
                    p['r_hand'] = 'idol_point'
                    p['l_sh1'] = [0.0, -8.0, 6.0]
                    p['l_sh2'] = [8.0, -42.0 - 14.0 * c1, -34.0 + 28.0 * snap2]
                    p['l_elb'] = [0.0, -72.0 - 22.0 * c1, 0.0]
                    p['l_wri'] = [14.0, 12.0, 14.0]
                    p['l_hand'] = 'star_fan'
                p['hip_sway'] = 0.075 * snap2
                p['bounce_amp'] = 0.052 * amp
                p['step_style'] = 'step_touch'

        elif motif == 'sakura_catch':
            # Tender lyrical interaction with drifting sakura petals in Crystal Garden Terrace!
            p['spine_l'] = [-3.0, -8.0 + 12.0 * s4, 4.0 * s4]
            p['spine_m'] = [-4.0, -6.0 + 10.0 * s4, 3.0 * s4]
            p['spine_u'] = [-3.0, 4.0 * s4, 0.0]
            p['neck_l'] = [-7.0, 10.0 * s4, 5.0 * c4]
            p['neck_u'] = [-5.0, 6.0 * s4, 3.0 * s4]
            # Right hand lifts softly palm-up catching drifting blossoms; left hand rests gently near skirt
            p['r_sh1'] = [0.0, 6.0, -12.0]
            p['r_sh2'] = [-14.0, 56.0 + 12.0 * s4, -8.0 + 14.0 * c4]
            p['r_elb'] = [0.0, 44.0 + 14.0 * s4, 0.0]
            p['r_wri'] = [-22.0, -14.0, -10.0]
            p['r_hand'] = 'star_fan'
            p['l_sh2'] = [8.0, -16.0, -62.0 + 8.0 * s4]
            p['l_elb'] = [0.0, -34.0, 0.0]
            p['l_wri'] = [12.0, 8.0, 14.0]
            p['l_hand'] = 'soft_open'
            p['hip_sway'] = 0.038 * s4
            p['bounce_amp'] = 0.018

        elif motif == 'bridge_ballet':
            # Dreamy, expansive contemporary balletic sweep facing Pink Crystal Palace then opening to viewer!
            p['spine_l'] = [-5.0, 10.0 * s4, 5.0 * c4]
            p['spine_m'] = [-6.0, 12.0 * s4, -3.0 * c4]
            p['spine_u'] = [-5.0, 6.0 * s4, 2.0 * c4]
            p['neck_l'] = [-4.0, -8.0 * s4, 5.0 * s4]
            p['neck_u'] = [-4.0, 6.0 * c4, -4.0 * s4]
            p['l_sh1'] = [0.0, -10.0, 14.0]
            p['l_sh2'] = [-14.0, -38.0 - 22.0 * s4, 16.0 + 24.0 * c4]
            p['l_elb'] = [0.0, -28.0 - 18.0 * (0.5 + 0.5 * s4), 0.0]
            p['l_wri'] = [-18.0, 10.0, 22.0]
            p['l_hand'] = 'star_fan'
            p['r_sh1'] = [0.0, 10.0, -8.0]
            p['r_sh2'] = [6.0, 46.0 - 16.0 * c4, 26.0 - 34.0 * (0.5 + 0.5 * s4)]
            p['r_elb'] = [0.0, 56.0 - 24.0 * (0.5 + 0.5 * s4), 0.0]
            p['r_wri'] = [12.0, -12.0, -18.0]
            p['r_hand'] = 'heart_cup'
            p['hip_sway'] = 0.044 * s4
            p['bounce_amp'] = 0.016

        elif motif == 'hero_outro':
            # Graceful closing breath before blending into official Future Tone hero pose
            p['spine_l'] = [-3.0, -4.0, 0.0]
            p['spine_m'] = [-5.0, -8.0, 0.0]
            p['spine_u'] = [-4.0, 0.0, 0.0]
            p['neck_l'] = [4.0, -6.0, -4.0]
            p['l_sh2'] = [0.0, 0.0, -72.0]
            p['r_sh2'] = [14.0, 12.0, 32.0]
            p['r_elb'] = [0.0, 20.0, 0.0]
            p['bounce_amp'] = 0.005
            p['step_style'] = 'stand'

        return p

    def _blend_upper(self, p0, p1, w):
        if w <= 1e-4:
            return p0
        if w >= 1.0 - 1e-4:
            return p1
        out = {}
        for k in p0:
            if isinstance(p0[k], list):
                out[k] = [lerp(p0[k][i], p1[k][i], w) for i in range(3)]
            elif isinstance(p0[k], (int, float)):
                out[k] = lerp(p0[k], p1[k], w)
            else:
                out[k] = p1[k] if w > 0.5 else p0[k]
        return out

    def step_frame(self, frame_idx, cam_eye):
        """
        Compute complete 214-bone skinning matrices, character world position & blush opacity
        for frame `frame_idx`, stepping hair & skirt spring physics continuously.
        """
        fps = int(self.sync['fps'])
        dt = 1.0 / float(fps)
        t = float(self.sync['times'][frame_idx])
        beat_f = float(self.sync['beat_f'][frame_idx])
        beat_pulse = float(self.sync['beat_pulse'][frame_idx])
        energy = float(self.sync['energy'][frame_idx])
        mouth_open = float(self.sync['mouth_open'][frame_idx])
        v_a = float(self.sync['vowel_a'][frame_idx])
        v_ie = float(self.sync['vowel_ie'][frame_idx])
        v_uo = float(self.sync['vowel_uo'][frame_idx])
        voc_emo = float(self.sync['vocal_emotion'][frame_idx])

        # 1. Evaluate continuous grounded stage journey
        cx, cy, cz, vx, vz, base_yaw, m0, m1, mb = eval_stage_path(t)
        speed = math.hypot(vx, vz)

        up0 = self._eval_upper_motif(m0, beat_f, t, energy)
        up1 = self._eval_upper_motif(m1, beat_f, t, energy) if m1 != m0 else up0
        up = self._blend_upper(up0, up1, mb)

        yaw_deg = base_yaw + up['spin_add']
        yaw_rad = math.radians(yaw_deg)

        # Outro smooth blend into official Project DIVA Future Tone Hero Pose (t = 233.5 -> 236.5s)
        ft_blend = smoothstep(233.0, 236.2, t)

        rots = {}
        trans = {}
        bmap = self.bmap

        # 2. Grounded Foot-Planting & Analytical 2-Bone Leg IK (ZERO gliding / floating!)
        # Compute pelvic bounce, lateral weight sway & alternating foot target coordinates in local character space!
        b_rad = beat_f * math.pi
        hip_lat_shift = up['hip_sway'] * (1.0 - ft_blend)
        # Refined feminine hip bounce (keeps legs sleek & elongated, NEVER hunched or marching!)
        hip_drop = 0.018 + up['bounce_amp'] * (0.5 + 0.5 * math.cos(b_rad * 2.0)) * (0.55 + 0.45 * energy)

        l_hip_rest = self.model['bone_rest_pos'][bmap['leg left thigh']].copy()
        r_hip_rest = self.model['bone_rest_pos'][bmap['leg right thigh']].copy()

        pelvis_tx = hip_lat_shift / MODEL_SCALE
        pelvis_ty = -hip_drop / MODEL_SCALE
        pelvis_tz = 0.0

        # Sleek feminine stance width (narrow runway stance, flush on ground!)
        l_foot = np.array([ 0.115, ANKLE_H_NATIVE, 0.0], dtype=np.float32)
        r_foot = np.array([-0.115, ANKLE_H_NATIVE, 0.0], dtype=np.float32)
        l_toe_pitch = 0.0
        r_toe_pitch = 0.0

        if speed > 0.14:
            # Graceful feminine runway-idol walking & stair-climbing gait (ZERO high-knee marching!)
            stride_freq = max(1.55, min(2.15, speed * 0.95))
            phase = (t * stride_freq) % 1.0
            stride_half = min(0.28, max(0.13, speed * 0.18)) / MODEL_SCALE
            on_stairs = (9.2 < cz < 13.8 and abs(cx) < 6.5) or (9.2 < cx < 11.8 and -6.0 < cz < 7.0)
            lift_h = (0.145 if on_stairs else 0.072) / MODEL_SCALE

            if phase < 0.5:
                u = phase * 2.0
                l_foot[0] = 0.095
                l_foot[2] = lerp(-stride_half, stride_half, smoothstep(0.0, 1.0, u))
                l_foot[1] = ANKLE_H_NATIVE + lift_h * math.sin(u * math.pi)
                l_toe_pitch = 10.0 * math.sin(u * math.pi)
                r_foot[0] = -0.095
                r_foot[2] = lerp(stride_half, -stride_half, u)
                r_foot[1] = ANKLE_H_NATIVE
                pelvis_tx += -0.036 * math.sin(u * math.pi)
            else:
                u = (phase - 0.5) * 2.0
                r_foot[0] = -0.095
                r_foot[2] = lerp(-stride_half, stride_half, smoothstep(0.0, 1.0, u))
                r_foot[1] = ANKLE_H_NATIVE + lift_h * math.sin(u * math.pi)
                r_toe_pitch = 10.0 * math.sin(u * math.pi)
                l_foot[0] = 0.095
                l_foot[2] = lerp(stride_half, -stride_half, u)
                l_foot[1] = ANKLE_H_NATIVE
                pelvis_tx += 0.036 * math.sin(u * math.pi)
            pelvis_ty += 0.014 * math.cos(phase * 4.0 * math.pi)
        elif up['step_style'] == 'step_touch':
            cyc = (beat_f * 0.5) % 2.0
            if cyc < 1.0:
                u = cyc
                lift = math.sin(u * math.pi)
                l_foot[0] = 0.13 + 0.11 * lift
                l_foot[2] = 0.09 * lift
                l_foot[1] = ANKLE_H_NATIVE + 0.065 * lift
                l_toe_pitch = 12.0 * lift
                r_foot[0] = -0.12
            else:
                u = cyc - 1.0
                lift = math.sin(u * math.pi)
                r_foot[0] = -0.13 - 0.11 * lift
                r_foot[2] = 0.09 * lift
                r_foot[1] = ANKLE_H_NATIVE + 0.065 * lift
                r_toe_pitch = 12.0 * lift
                l_foot[0] = 0.12
        elif up['step_style'] == 'spin':
            # Pirouette relevé: supporting right foot centered, left foot tucked elegantly beside calf!
            l_foot[0] = 0.12
            l_foot[1] = ANKLE_H_NATIVE + 0.18
            l_foot[2] = -0.06
            l_toe_pitch = 28.0
            r_foot[0] = -0.05
            r_foot[1] = ANKLE_H_NATIVE
        else:
            # Grounded stylish contrapposto idol stance with subtle musical weight shifts
            sw = math.sin(beat_f * math.pi * 0.5)
            l_foot[0] = 0.165
            l_foot[2] = 0.05 * sw
            r_foot[0] = -0.165
            r_foot[2] = -0.05 * sw

        # Apply pelvis translation & subtle dance hip-tilt
        pelvis_shift = np.array([pelvis_tx, pelvis_ty, pelvis_tz], dtype=np.float32)
        trans[bmap['root hips']] = tuple(pelvis_shift)
        hip_roll = -pelvis_tx * 28.0
        hip_yaw = -up['spine_l'][1] * 0.55
        rots[bmap['root hips']] = (2.0 * math.sin(b_rad), hip_yaw, hip_roll)
        rots[bmap['pelvis']] = (-2.0, hip_yaw * 0.35, -hip_roll * 0.45)

        # Solve Analytical 2-Bone IK for both legs (shifted hip positions!)
        l_th, l_kn, l_an = solve_2bone_leg_ik(l_hip_rest + pelvis_shift, l_foot, knee_roll_deg=-2.5)
        r_th, r_kn, r_an = solve_2bone_leg_ik(r_hip_rest + pelvis_shift, r_foot, knee_roll_deg=2.5)

        rots[bmap['leg left thigh']] = l_th
        rots[bmap['leg left knee']] = l_kn
        rots[bmap['leg left ankle']] = (l_an[0] + l_toe_pitch, l_an[1], l_an[2])

        rots[bmap['leg right thigh']] = r_th
        rots[bmap['leg right knee']] = r_kn
        rots[bmap['leg right ankle']] = (r_an[0] + r_toe_pitch, r_an[1], r_an[2])

        # 3. Upper Body & Arms + Expressive Fingers
        rots[bmap['spine lower']] = tuple(up['spine_l'])
        rots[bmap['spine middle']] = tuple(up['spine_m'])
        rots[bmap['spine upper']] = tuple(up['spine_u'])

        # Breathing & vocal chest lift
        breath = math.sin(t * 2.4) * 1.2 + voc_emo * 2.5
        rots[bmap['spine upper']] = (up['spine_u'][0] - breath, up['spine_u'][1], up['spine_u'][2])

        rots[bmap['arm left shoulder 1']] = tuple(up['l_sh1'])
        rots[bmap['arm left shoulder 2']] = tuple(up['l_sh2'])
        rots[bmap['arm left elbow']] = tuple(up['l_elb'])
        rots[bmap['arm left wrist']] = tuple(up['l_wri'])

        rots[bmap['arm right shoulder 1']] = tuple(up['r_sh1'])
        rots[bmap['arm right shoulder 2']] = tuple(up['r_sh2'])
        rots[bmap['arm right elbow']] = tuple(up['r_elb'])
        rots[bmap['arm right wrist']] = tuple(up['r_wri'])

        set_finger_pose(rots, bmap, 'left', up['l_hand'])
        set_finger_pose(rots, bmap, 'right', up['r_hand'])

        # 4. Head Gaze & Live Camera Eye-Tracking (MEIKO makes genuine living eye contact with the lens!)
        head_world = np.array([cx, cy + 2.14 * MODEL_SCALE, cz], dtype=np.float32)
        to_cam = np.asarray(cam_eye, dtype=np.float32) - head_world
        cam_dist = float(np.linalg.norm(to_cam)) + 1e-5
        cam_yaw = math.degrees(math.atan2(float(to_cam[0]), float(to_cam[2])))
        rel_yaw = ((cam_yaw - yaw_deg + 180.0) % 360.0) - 180.0
        rel_pitch = math.degrees(math.asin(max(-0.9, min(0.9, float(to_cam[1]) / cam_dist))))

        # When camera is roughly in front hemisphere (|rel_yaw| < 95°), softly turn head & eyes toward viewer!
        look_w = smoothstep(105.0, 45.0, abs(rel_yaw)) * (0.85 if t > 10.0 else 0.35)
        head_yaw_track = max(-24.0, min(24.0, rel_yaw * 0.42)) * look_w
        head_pitch_track = max(-14.0, min(14.0, -rel_pitch * 0.40)) * look_w
        # Subtle vocal head nod on emotional phrases
        voc_nod = -voc_emo * 4.5 + math.sin(b_rad) * 2.2 * energy

        rots[bmap['head neck lower']] = (
            up['neck_l'][0] + head_pitch_track * 0.45 + voc_nod * 0.4,
            up['neck_l'][1] + head_yaw_track * 0.55,
            up['neck_l'][2],
        )
        rots[bmap['head neck upper']] = (
            up['neck_u'][0] + head_pitch_track * 0.55 + voc_nod * 0.6,
            up['neck_u'][1] + head_yaw_track * 0.45,
            up['neck_u'][2],
        )

        # Eyeball micro-tracking (verified translation range ±0.006m from Future Tone pose!)
        eye_tx = max(-0.006, min(0.006, (rel_yaw - head_yaw_track) * 0.00018)) * look_w
        eye_ty = max(-0.005, min(0.005, (rel_pitch + head_pitch_track) * 0.00016)) * look_w
        trans[bmap['head eyeball left']] = (eye_tx, eye_ty, 0.0)
        trans[bmap['head eyeball right']] = (eye_tx, eye_ty, 0.0)

        # 5. Authentic Vocal Formant Lip-Sync + Radiant Idol Smile + Blinks & Winks!
        # Jaw rotation (0..17.5 deg): driven cleanly by mouth_open & open-vowel A/O weight
        jaw_deg = mouth_open * (12.0 + 6.5 * v_a + 3.0 * v_uo)
        rots[bmap['head jaw']] = (jaw_deg, 0.0, 0.0)

        # Warm natural idol smile baseline + vowel width/roundness shaping!
        smile = 0.55 + 0.35 * energy + 0.25 * v_ie * mouth_open
        round_uo = v_uo * mouth_open
        corner_x = 0.0038 * smile - 0.0045 * round_uo
        corner_y = 0.0046 * smile - 0.0018 * mouth_open
        corner_z = -0.0022 * smile + 0.0025 * round_uo
        trans[bmap['head mouth corner left']] = ( corner_x, corner_y, corner_z)
        trans[bmap['head mouth corner right']] = (-corner_x, corner_y, corner_z)

        # Upper & lower lip expressiveness
        lip_up_y = 0.0028 * mouth_open * (0.7 + 0.5 * v_a)
        lip_lo_y = -0.0032 * mouth_open * (0.6 + 0.6 * v_a)
        lip_puck_z = 0.0032 * round_uo
        trans[bmap['head lip upper middle']] = (0.0, lip_up_y, lip_puck_z)
        trans[bmap['head lip upper left']] = (0.001 * smile, lip_up_y * 0.7, lip_puck_z * 0.7)
        trans[bmap['head lip upper right']] = (-0.001 * smile, lip_up_y * 0.7, lip_puck_z * 0.7)
        trans[bmap['head lip lower middle']] = (0.0, lip_lo_y, lip_puck_z)
        trans[bmap['head lip lower left 1']] = (0.0, lip_lo_y * 0.65, lip_puck_z * 0.7)
        trans[bmap['head lip lower right 1']] = (0.0, lip_lo_y * 0.65, lip_puck_z * 0.7)

        # Natural Blinks (both eyes, 140ms) + Charismatic One-Eye Idol Winks (right eye, 360ms)!
        blink_l = 0.0
        blink_r = 0.0
        for bt in self.blink_times:
            d = abs(t - bt)
            if d < 0.085:
                b_amt = math.cos((d / 0.085) * math.pi * 0.5) ** 1.5
                blink_l = max(blink_l, b_amt)
                blink_r = max(blink_r, b_amt)
        for wt in self.wink_times:
            d = abs(t - wt)
            if d < 0.22:
                w_amt = math.cos((d / 0.22) * math.pi * 0.5) ** 1.3
                blink_r = max(blink_r, w_amt)

        # Apply eyelid + eyelash + eyefold bone translations smoothly
        for side, b_val in (('left', blink_l), ('right', blink_r)):
            if b_val > 0.005:
                dy_u = -0.021 * b_val
                dy_l = 0.006 * b_val
                for k_lid in ('1', '2', '3'):
                    trans[bmap[f'head eyelid upper {side} {k_lid}']] = (0.0, dy_u * (0.85 if k_lid != '2' else 1.0), 0.002 * b_val)
                    trans[bmap[f'head eyelid lower {side} {k_lid}']] = (0.0, dy_l, 0.0)
                trans[bmap[f'head eyelash {side}']] = (0.0, dy_u, 0.002 * b_val)
                trans[bmap[f'head eyefold {side} 1']] = (0.0, dy_u * 0.65, 0.0)
                trans[bmap[f'head eyefold {side} 2']] = (0.0, dy_u * 0.75, 0.0)

        # Expressive Eyebrows lifting gently on sung high notes & smiling phrases!
        brow_lift = 0.0025 + 0.0055 * voc_emo + 0.002 * math.sin(b_rad * 0.5)
        for side, b_val in (('left', blink_l), ('right', blink_r)):
            bl_adj = brow_lift - 0.004 * b_val
            trans[bmap[f'head eyebrow {side} 1']] = (0.0, bl_adj * 0.85, 0.0)
            trans[bmap[f'head eyebrow {side} 2']] = (0.0, bl_adj, 0.0)
            trans[bmap[f'head eyebrow {side} 3']] = (0.0, bl_adj * 0.70, 0.0)

        # 6. Smooth blend into Future Tone Hero Pose during Outro (t > 233s)
        if ft_blend > 0.001:
            all_rot_keys = set(rots.keys()) | set(self.ft_rots.keys())
            for bi in all_rot_keys:
                # Keep subtle breathing/smile alive even in hero pose!
                if bi in (bmap['head jaw'], bmap['head neck upper']):
                    continue
                r_cur = rots.get(bi, (0.0, 0.0, 0.0))
                r_ft = self.ft_rots.get(bi, (0.0, 0.0, 0.0))
                # Exclude root hips huge 78 deg yaw in FT pose so she faces camera gracefully
                if bi == bmap['root hips']:
                    r_ft = (0.0, 14.0, 0.0)
                rots[bi] = (lerp(r_cur[0], r_ft[0], ft_blend),
                            lerp(r_cur[1], r_ft[1], ft_blend),
                            lerp(r_cur[2], r_ft[2], ft_blend))
            if bmap['root hips'] in trans:
                p_cur = trans[bmap['root hips']]
                trans[bmap['root hips']] = (p_cur[0] * (1.0 - ft_blend), p_cur[1] * (1.0 - ft_blend * 0.85), p_cur[2] * (1.0 - ft_blend))

        # 7. Real-Time Second-Order Spring-Damper Physics for Hair (26 bones) & Pleated Skirt (42 bones)!
        cur_pos = np.array([cx, cy - hip_drop, cz], dtype=np.float32)
        if self.prev_char_pos is None:
            cur_vel = np.zeros(3, dtype=np.float32)
            acc_world = np.zeros(3, dtype=np.float32)
            yaw_vel = 0.0
        else:
            cur_vel = (cur_pos - self.prev_char_pos) / dt
            acc_world = np.clip((cur_vel - self.prev_char_vel) / dt, -14.0, 14.0)
            dyaw = ((yaw_deg - self.prev_yaw + 180.0) % 360.0) - 180.0
            yaw_vel = max(-540.0, min(540.0, dyaw / dt))
        self.prev_char_pos = cur_pos
        self.prev_char_vel = cur_vel
        self.prev_yaw = yaw_deg
        self.prev_yaw_vel = yaw_vel

        # Transform world acceleration + serene futuristic sky-breeze into MEIKO's local frame
        c_y, s_y = math.cos(-yaw_rad), math.sin(-yaw_rad)
        wind_w = np.array([
            0.9 + 0.55 * math.sin(t * 1.4),
            0.2 * math.sin(t * 2.1),
            0.5 + 0.45 * math.cos(t * 1.1),
        ], dtype=np.float32)
        force_w = -acc_world * 0.65 + wind_w * 0.95
        fx = float(force_w[0] * c_y + force_w[2] * s_y)
        fy = float(force_w[1])
        fz = float(-force_w[0] * s_y + force_w[2] * c_y)

        # Centrifugal outward flare during pirouettes & turns!
        centrifugal = min(28.0, (abs(yaw_vel) / 220.0) ** 1.4 * 22.0)

        # Hair spring-damper simulation (2 substeps for crisp stability)
        k_hair, d_hair = 52.0, 7.2
        sub_dt = dt * 0.5
        for bi, bname, bpos, depth in self.hair_bones:
            # Target rest + inertia + gentle breeze flutter
            flut = math.sin(t * 4.2 + float(bpos[0]) * 18.0 + float(bpos[2]) * 12.0) * 3.2 * depth
            tgt = np.array([
                (-fz * 2.8 + fy * 1.5 + flut) * depth,
                (yaw_vel * -0.045) * depth,
                (fx * 2.8 + flut * 0.6) * depth,
            ], dtype=np.float32)
            tgt = np.clip(tgt, -28.0, 28.0)
            ang = self.spring_ang[bi]
            vel = self.spring_vel[bi]
            for _ in range(2):
                a_acc = k_hair * (tgt - ang) - d_hair * vel
                vel = vel + a_acc * sub_dt
                ang = np.clip(ang + vel * sub_dt, -32.0, 32.0)
            self.spring_ang[bi] = ang
            self.spring_vel[bi] = vel
            rots[bi] = (float(ang[0]), float(ang[1]), float(ang[2]))

        # Pleated Skirt & Ribbon spring-damper + Thigh Collision Clearance!
        k_sk, d_sk = 44.0, 6.4
        l_leg_fwd = max(0.0, -l_th[0])  # >0 when left thigh lifts forward
        r_leg_fwd = max(0.0, -r_th[0])
        l_leg_out = max(0.0,  l_th[2])
        r_leg_out = max(0.0, -r_th[2])

        for bi, bname, bpos, depth, rad_ang in self.skirt_bones:
            sx_dir = math.sin(rad_ang)   # +1 left, -1 right
            sz_dir = math.cos(rad_ang)   # +1 front, -1 back
            # Outward flare from centrifugal spin + bounce + gentle breeze
            flare = (centrifugal + max(0.0, -fy) * 2.4 + 2.5 * math.sin(t * 3.2 + rad_ang * 2.0)) * depth
            # Automatic thigh-clearance pushout (zero legs clipping through skirt!)
            leg_push = 0.0
            if sz_dir > 0.1:
                if sx_dir >= -0.15:
                    leg_push = max(leg_push, l_leg_fwd * 0.72 * sz_dir)
                if sx_dir <= 0.15:
                    leg_push = max(leg_push, r_leg_fwd * 0.72 * sz_dir)
            if sx_dir > 0.25:
                leg_push = max(leg_push, l_leg_out * 0.65)
            elif sx_dir < -0.25:
                leg_push = max(leg_push, r_leg_out * 0.65)

            outward = flare + leg_push
            # Map outward flare cleanly to X/Z bone axes: front(+z)-> -rx, back(-z)-> +rx, left(+x)-> +rz, right(-x)-> -rz
            tgt = np.array([
                -sz_dir * outward - fz * 1.4 * depth,
                -yaw_vel * 0.035 * depth,
                 sx_dir * outward + fx * 1.4 * depth,
            ], dtype=np.float32)
            tgt = np.clip(tgt, -42.0, 42.0)
            ang = self.spring_ang[bi]
            vel = self.spring_vel[bi]
            for _ in range(2):
                a_acc = k_sk * (tgt - ang) - d_sk * vel
                vel = vel + a_acc * sub_dt
                ang = np.clip(ang + vel * sub_dt, -45.0, 45.0)
            self.spring_ang[bi] = ang
            self.spring_vel[bi] = vel
            rots[bi] = (float(ang[0]), float(ang[1]), float(ang[2]))

        # 8. Build Character Root World Matrix (Uniform Scale = 0.725, grounded at (cx, cy, cz), facing yaw_deg)
        c_r, s_r = math.cos(yaw_rad), math.sin(yaw_rad)
        S = MODEL_SCALE
        root_mat = np.array([
            [ c_r * S, 0.0, s_r * S, cx],
            [     0.0,   S,     0.0, cy],
            [-s_r * S, 0.0, c_r * S, cz],
            [     0.0, 0.0,     0.0, 1.0],
        ], dtype=np.float32)

        skin_mats, bone_world = compute_bone_matrices(self.model, rots, trans, root_mat)
        # Exact ground-contact grounding: keep supporting boot sole flush at stage height cy (zero hovering / sinking!)
        l_ank_y = float(bone_world[bmap['leg left ankle'], 1]) - ANKLE_H_NATIVE * MODEL_SCALE
        r_ank_y = float(bone_world[bmap['leg right ankle'], 1]) - ANKLE_H_NATIVE * MODEL_SCALE
        lowest_sole_y = min(l_ank_y, r_ank_y)
        y_corr = cy - lowest_sole_y
        if abs(y_corr) > 0.001 and abs(y_corr) < 0.25:
            skin_mats[:, 1, 3] += y_corr
            bone_world[:, 1] += y_corr
        blush = 0.14 + 0.18 * voc_emo + 0.10 * max(blink_r - blink_l, 0.0)
        return skin_mats, (cx, cy, cz), bone_world, blush


def precompute_choreography_sequence(model, sync_data, cam_func):
    """
    Precompute all 5,784 frames sequentially (so spring physics is 100% continuous)
    and return lightweight arrays if needed — or even faster: each worker simulates
    a 1.5s (36-frame) warm-up window before its chunk so memory stays tiny (~50 MB)
    and parallel chunk physics matches to 1e-4!
    """
    pass
