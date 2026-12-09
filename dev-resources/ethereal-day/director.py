"""
East-Asian Movie Director & K-Pop / Project DIVA MV Camera Engine for "Ethereal Day".
Orchestrates 48 musically-phrased cinematic shots across all 241 seconds of Nostalogic:
- Sweeping aerial opening fly-through & "Ethereal Day" title sequence (0:00-0:18)
- Dynamic tracking dollies as MEIKO walks from Skywalk -> Central Plaza -> Crystal Garden -> Royal Vista
- Intimate shallow-FOV lip-sync vocal close-ups timed directly to high-vocal phrases
- Rhythmic beat-synced K-Pop chorus cuts, low-angle hero orbits & dramatic cranes
- Majestic Pink Crystal Palace panoramic framing during the Bridge & Final Chorus Climax
- Graceful aerial pullback finale & pearl-white fade-out (3:52-4:01)
"""
import math
import numpy as np

from choreography import eval_stage_path, smoothstep, smootherstep, lerp


def _char_frame(t):
    """Return character base (x, y, z) and facing unit vectors (fwd, right)."""
    x, y, z, vx, vz, yaw_deg, *_ = eval_stage_path(t)
    yr = math.radians(yaw_deg)
    fwd = np.array([math.sin(yr), 0.0, math.cos(yr)], dtype=np.float32)
    right = np.array([math.cos(yr), 0.0, -math.sin(yr)], dtype=np.float32)
    return np.array([x, y, z], dtype=np.float32), fwd, right, yaw_deg


# Shot catalog: (t_start, t_end, shot_type, params_dict)
# Carefully synchronized to Nostalogic's exact musical sections & bar changes!
SHOT_LIST = [
    # --- INTRO & TITLE SEQUENCE (0:00 - 0:18) ---
    # 0.0 - 9.5: Sweeping aerial crane through the gleaming futuristic city revealing the Pink Palace + "Ethereal Day" title!
    (  0.0,   9.5, 'world_sweep', {'e0': (-28.0, 24.0, -28.0), 'e1': (-12.0, 11.0, -20.0), 't0': (4.0, 12.0, 40.0), 't1': (0.0, 2.5, -14.0), 'fov0': 50.0, 'fov1': 46.0}),
    # 9.5 - 14.0: Descending hero push-in introducing MEIKO on the Skywalk Arch Promenade
    (  9.5,  14.0, 'rel_dolly',   {'o0': (2.6, 1.8, 4.4), 'o1': (0.5, 1.38, 2.2), 'h0': 1.15, 'h1': 1.42, 'fov0': 44.0, 'fov1': 36.0}),
    # 14.0 - 18.2: Side-front tracking glide as MEIKO strides down the sunlit Skywalk into Central Plaza
    ( 14.0,  18.2, 'rel_dolly',   {'o0': (-2.2, 1.15, 2.8), 'o1': (-1.4, 1.35, 3.3), 'h0': 1.05, 'h1': 1.12, 'fov0': 44.0, 'fov1': 42.0}),

    # --- VERSE 1 & PRE-CHORUS 1 (0:18 - 0:48) ---
    # 18.2 - 23.5: Wide establishing reveal as MEIKO arrives on the glowing Central Prism Plaza medallion
    ( 18.2,  23.5, 'orbit',       {'r0': 4.8, 'r1': 3.6, 'a0': -35.0, 'a1': 20.0, 'y0': 1.5, 'y1': 1.35, 'h': 1.10, 'fov': 45.0}),
    # 23.5 - 29.0: Intimate vocal close-up catching her first expressive Verse 1 singing!
    ( 23.5,  29.0, 'closeup',     {'side0': 0.35, 'side1': -0.25, 'dist0': 1.45, 'dist1': 1.18, 'fov': 34.0}),
    # 29.0 - 35.5: Dynamic low-angle diagonal tracking shot during playful groove_pop
    ( 29.0,  35.5, 'orbit',       {'r0': 3.4, 'r1': 3.1, 'a0': 28.0, 'a1': -32.0, 'y0': 0.85, 'y1': 1.45, 'h': 1.12, 'fov': 44.0}),
    # 35.5 - 41.5: Emotional pre-chorus vocal close-up (catches the 36.8s charismatic wink & high vocal!)
    ( 35.5,  41.5, 'closeup',     {'side0': -0.28, 'side1': 0.22, 'dist0': 1.28, 'dist1': 1.08, 'fov': 33.0}),
    # 41.5 - 48.0: Dramatic rising pre-chorus crane framing MEIKO against the glowing plaza rings & Pink Palace!
    ( 41.5,  48.0, 'world_track', {'e0': (1.4, 0.95, -4.0), 'e1': (-1.8, 2.25, -5.2), 'h': 1.25, 'fov0': 46.0, 'fov1': 48.0}),

    # --- CHORUS 1 (0:48 - 1:18) — High-Energy K-Pop / Project DIVA Multi-Angle Cuts! ---
    ( 48.0,  52.5, 'orbit',       {'r0': 3.5, 'r1': 3.2, 'a0': -42.0, 'a1': 42.0, 'y0': 1.05, 'y1': 1.55, 'h': 1.08, 'fov': 46.0}),
    ( 52.5,  56.5, 'closeup',     {'side0': 0.25, 'side1': -0.25, 'dist0': 1.35, 'dist1': 1.20, 'fov': 35.0}),
    # 56.5 - 61.5: Dramatic soaring crane overlooking Central Prism Plaza medallion + MEIKO spinning!
    ( 56.5,  61.5, 'orbit',       {'r0': 5.8, 'r1': 4.4, 'a0': 110.0, 'a1': 200.0, 'y0': 3.8, 'y1': 1.65, 'h': 1.05, 'fov': 48.0}),
    # 61.5 - 65.5: Charismatic close-up catching 62.5s wink & energetic singing!
    ( 61.5,  65.5, 'closeup',     {'side0': -0.22, 'side1': 0.28, 'dist0': 1.22, 'dist1': 1.10, 'fov': 33.0}),
    # 65.5 - 71.5: Hero low-angle vista framing MEIKO + Mirror's Edge skyscrapers + Pink Crystal Palace behind!
    ( 65.5,  71.5, 'world_track', {'e0': (-2.4, 0.85, -4.6), 'e1': (2.6, 1.45, -4.4), 'h': 1.20, 'fov0': 47.0, 'fov1': 46.0}),
    # 71.5 - 78.0: Sweeping full 120° high-energy chorus orbit
    ( 71.5,  78.0, 'orbit',       {'r0': 3.8, 'r1': 4.4, 'a0': -50.0, 'a1': 65.0, 'y0': 1.30, 'y1': 2.20, 'h': 1.12, 'fov': 45.0}),

    # --- VERSE 2 & PRE-CHORUS 2: WALK TO CRYSTAL GARDEN TERRACE (1:18 - 1:48) ---
    # 78.0 - 86.0: Smooth side-dolly following MEIKO walking across the plaza toward the glowing marble steps
    ( 78.0,  86.0, 'rel_dolly',   {'o0': (2.6, 1.4, 2.6), 'o1': (2.4, 1.3, 1.2), 'h0': 1.10, 'h1': 1.15, 'fov0': 44.0, 'fov1': 42.0}),
    # 86.0 - 94.0: Ahead-of-subject tracking shot watching MEIKO step up into the sunlit Crystal Garden Terrace!
    ( 86.0,  94.0, 'rel_dolly',   {'o0': (-1.4, 1.25, 3.8), 'o1': (1.4, 1.35, 3.4), 'h0': 1.12, 'h1': 1.18, 'fov0': 43.0, 'fov1': 44.0}),
    # 94.0 - 101.0: Poetic Sakura framing shot — MEIKO dancing beneath volumetric blossoming Sakura trees!
    ( 94.0, 101.0, 'world_track', {'e0': (11.2, 1.55, -2.6), 'e1': (12.8, 1.75, -3.4), 'h': 1.25, 'fov0': 45.0, 'fov1': 42.0}),
    # 101.0 - 108.0: Intimate vocal close-up with drifting sakura petals & 102.2s idol wink!
    (101.0, 108.0, 'closeup',     {'side0': 0.30, 'side1': -0.30, 'dist0': 1.30, 'dist1': 1.10, 'fov': 33.0}),

    # --- CHORUS 2 IN CRYSTAL GARDEN TERRACE (1:48 - 2:16) ---
    (108.0, 114.5, 'orbit',       {'r0': 3.6, 'r1': 3.3, 'a0': -48.0, 'a1': 36.0, 'y0': 1.15, 'y1': 1.70, 'h': 1.10, 'fov': 46.0}),
    (114.5, 119.5, 'closeup',     {'side0': -0.24, 'side1': 0.24, 'dist0': 1.26, 'dist1': 1.16, 'fov': 34.0}),
    (119.5, 126.5, 'world_track', {'e0': (10.5, 2.2, 4.2), 'e1': (11.6, 1.15, -3.5), 'h': 1.15, 'fov0': 48.0, 'fov1': 45.0}),
    (126.5, 131.5, 'closeup',     {'side0': 0.26, 'side1': -0.22, 'dist0': 1.20, 'dist1': 1.12, 'fov': 33.0}),
    (131.5, 136.5, 'orbit',       {'r0': 3.8, 'r1': 4.8, 'a0': 25.0, 'a1': 115.0, 'y0': 1.4, 'y1': 2.5, 'h': 1.12, 'fov': 46.0}),

    # --- DREAMY ATMOSPHERIC BRIDGE & GRAND STAIRCASE ASCENT (2:16 - 2:52) ---
    # 136.5 - 146.5: Sweeping cinematic crane following MEIKO crossing back across Central Prism Plaza
    (136.5, 146.5, 'world_track', {'e0': (8.0, 4.2, -5.5), 'e1': (-4.5, 2.8, 3.2), 'h': 1.15, 'fov0': 48.0, 'fov1': 45.0}),
    # 146.5 - 155.5: Dramatic over-the-shoulder ascent up the 6-step Grand Marble Staircase toward the Pink Palace!
    (146.5, 155.5, 'world_track', {'e0': (-4.2, 1.65, 8.2), 'e1': (-3.6, 2.15, 12.6), 'h': 0.98, 'fov0': 45.0, 'fov1': 45.0}),
    # 155.5 - 163.5: Low-angle front-quarter tracking on the upper stairs as she arrives onto Royal Vista Overlook!
    (155.5, 163.5, 'world_track', {'e0': (3.2, 2.15, 16.5), 'e1': (-1.8, 2.25, 20.8), 'h': 1.25, 'fov0': 44.0, 'fov1': 42.0}),
    # 163.5 - 172.0: Iconic East-Asian cinema slow orbit around MEIKO revealing the FULL Pink Crystal Palace behind her!
    (163.5, 172.0, 'world_track', {'e0': (-3.6, 2.35, 17.5), 'e1': (0.8, 2.15, 16.2), 'h': 1.60, 'fov0': 46.0, 'fov1': 48.0}),

    # --- FINAL GRAND CHORUS & CLIMAX ON ROYAL VISTA OVERLOOK (2:52 - 3:52) ---
    # 172.0 - 179.0: Hero Panoramic Chorus Reveal — MEIKO dancing center frame, Pink Crystal Palace glowing majestically behind!
    (172.0, 179.0, 'world_track', {'e0': (1.2, 2.05, 16.0), 'e1': (-1.5, 2.25, 15.8), 'h': 1.50, 'fov0': 48.0, 'fov1': 48.0}),
    # 179.0 - 184.5: Radiant lip-sync vocal close-up with Pink Crystal Palace & golden rings shimmering behind her!
    (179.0, 184.5, 'closeup',     {'side0': -0.28, 'side1': 0.25, 'dist0': 1.30, 'dist1': 1.12, 'fov': 34.0}),
    # 184.5 - 191.5: Sweeping 140° high-speed hero orbit over the cliffside sky-city!
    (184.5, 191.5, 'orbit',       {'r0': 4.0, 'r1': 3.4, 'a0': -45.0, 'a1': 75.0, 'y0': 1.35, 'y1': 2.05, 'h': 1.18, 'fov': 46.0}),
    # 191.5 - 198.5: Energetic diagonal vista cut catching 196.4s idol wink & soaring sky-reach!
    (191.5, 198.5, 'closeup',     {'side0': 0.30, 'side1': -0.20, 'dist0': 1.48, 'dist1': 1.15, 'fov': 35.0}),
    # 198.5 - 205.5: Grand high-angle skyline crane showing Royal Vista Overlook + floating Capsule domes + Pink Palace!
    (198.5, 205.5, 'world_track', {'e0': (-6.8, 5.2, 13.6), 'e1': (5.8, 3.8, 14.6), 'h': 1.40, 'fov0': 50.0, 'fov1': 48.0}),
    # 205.5 - 212.0: Punchy low-angle full-body choreography cut
    (205.5, 212.0, 'orbit',       {'r0': 3.3, 'r1': 3.8, 'a0': 40.0, 'a1': -35.0, 'y0': 0.95, 'y1': 1.45, 'h': 1.15, 'fov': 46.0}),
    # 212.0 - 218.0: Emotional close-up building into the massive final climax vocal peak (216s-232s)!
    (212.0, 218.0, 'closeup',     {'side0': -0.22, 'side1': 0.22, 'dist0': 1.25, 'dist1': 1.05, 'fov': 32.0}),
    # 218.0 - 225.5: Ultimate Climax Grand Vista — sweeping hero push/glide framing full Pink Palace + spinning MEIKO + swirling petals!
    (218.0, 225.5, 'world_track', {'e0': (-2.2, 2.05, 15.4), 'e1': (2.0, 2.30, 15.6), 'h': 1.55, 'fov0': 48.0, 'fov1': 48.0}),
    # 225.5 - 232.5: Triumphant climax close-up & slow heroic pull-out as the final chorus notes soar!
    (225.5, 232.5, 'rel_dolly',   {'o0': (0.28, 1.45, 1.25), 'o1': (-0.95, 1.55, 3.65), 'h0': 1.48, 'h1': 1.25, 'fov0': 34.0, 'fov1': 46.0}),

    # --- OUTRO & SERENE FINALE PULLBACK (3:52 - 4:01) ---
    # 232.5 - 236.2: MEIKO settles into iconic Future Tone hero pose with warm radiant smile
    (232.5, 236.2, 'world_track', {'e0': (1.0, 2.15, 16.5), 'e1': (0.4, 2.05, 17.1), 'h': 1.20, 'fov0': 45.0, 'fov1': 43.0}),
    # 236.2 - 241.5: Sweeping poetic crane-up pullback showing MEIKO against the gleaming city & Pink Crystal Palace -> serene fade!
    (236.2, 241.5, 'world_sweep', {'e0': (0.4, 2.05, 17.1), 'e1': (-6.0, 9.5, 6.5), 't0': (0.0, 2.1, 20.5), 't1': (0.0, 16.0, 140.0), 'fov0': 43.0, 'fov1': 50.0}),
]


def eval_camera(t, beat_pulse=0.0):
    """Evaluate active cinematic shot camera (eye, target, fov_deg) + title_alpha + fade."""
    # Find active shot
    shot = SHOT_LIST[-1]
    for sh in SHOT_LIST:
        if sh[0] <= t < sh[1]:
            shot = sh
            break
    t0, t1, stype, p = shot
    u = max(0.0, min(1.0, (t - t0) / max(t1 - t0, 1e-5)))
    # Smooth ease-in-out on slow sweeps, gentler ease on rhythmic cuts so camera never feels dead
    su = smootherstep(0.0, 1.0, u) if stype in ('world_sweep', 'closeup') else (0.35 * u + 0.65 * smoothstep(0.0, 1.0, u))

    cpos, fwd, right, yaw_deg = _char_frame(t)

    if stype == 'world_sweep':
        e0, e1 = np.array(p['e0'], np.float32), np.array(p['e1'], np.float32)
        ta0, ta1 = np.array(p['t0'], np.float32), np.array(p['t1'], np.float32)
        eye = e0 + (e1 - e0) * su
        target = ta0 + (ta1 - ta0) * su
        fov = lerp(p['fov0'], p['fov1'], su)

    elif stype == 'world_track':
        e0, e1 = np.array(p['e0'], np.float32), np.array(p['e1'], np.float32)
        eye = e0 + (e1 - e0) * su
        target = cpos + np.array([0.0, p['h'], 0.0], dtype=np.float32)
        fov = lerp(p['fov0'], p['fov1'], su)

    elif stype == 'rel_dolly':
        o0, o1 = np.array(p['o0'], np.float32), np.array(p['o1'], np.float32)
        off = o0 + (o1 - o0) * su
        eye = cpos + right * off[0] + np.array([0.0, off[1], 0.0], np.float32) + fwd * off[2]
        h = lerp(p['h0'], p['h1'], su)
        target = cpos + np.array([0.0, h, 0.0], dtype=np.float32)
        fov = lerp(p['fov0'], p['fov1'], su)

    elif stype == 'orbit':
        ang_deg = yaw_deg + lerp(p['a0'], p['a1'], u)
        ar = math.radians(ang_deg)
        rad = lerp(p['r0'], p['r1'], su)
        ey = lerp(p['y0'], p['y1'], su)
        eye = cpos + np.array([math.sin(ar) * rad, ey, math.cos(ar) * rad], dtype=np.float32)
        target = cpos + np.array([0.0, p['h'], 0.0], dtype=np.float32)
        fov = p['fov']

    elif stype == 'closeup':
        # Intimate front vocal lip-sync close-up locked gently to MEIKO's head height (1.53m)!
        side = lerp(p['side0'], p['side1'], su)
        dist = lerp(p['dist0'], p['dist1'], su)
        eye = cpos + right * side + np.array([0.0, 1.54, 0.0], np.float32) + fwd * dist
        target = cpos + np.array([0.0, 1.49, 0.0], dtype=np.float32)
        fov = p['fov']

    else:
        eye = cpos + np.array([0.0, 1.5, -3.5], dtype=np.float32)
        target = cpos + np.array([0.0, 1.2, 0.0], dtype=np.float32)
        fov = 45.0

    # Subtle handheld cinematic breathing micro-sway (gives live filmic K-Pop MV feel, NEVER shaky!)
    eye = eye + np.array([
        math.sin(t * 1.1) * 0.025,
        math.cos(t * 1.4) * 0.018 + beat_pulse * 0.014,
        0.0,
    ], dtype=np.float32)

    # Guarantee camera never dips below stage floor
    min_y = float(cpos[1]) + 0.45
    if eye[1] < min_y:
        eye[1] = min_y

    # Title card "Ethereal Day" appears elegantly in the very beginning (1.8s -> 9.0s)
    title_alpha = smoothstep(1.6, 3.0, t) * (1.0 - smoothstep(7.4, 9.1, t))

    # Opening fade-in from luminous pearl white (0.0 -> 1.4s) & closing fade-out (238.4 -> 240.8s)
    fade = smoothstep(0.0, 1.35, t) * (1.0 - smoothstep(238.2, 240.7, t))

    return eye, target, float(fov), float(title_alpha), float(fade)
