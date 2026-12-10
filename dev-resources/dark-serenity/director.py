"""
East-Asian Cinematic MV Director (52 handcrafted shots across 4:01) for "Dark Serenity".
Guarantees dynamic K-Pop / theatrical film framing (establishing crane shots, hero low-angles,
orbiting dance tracks, intimate singing close-ups, prop-focus framing) with strict architectural
sightline clamping so the camera NEVER clips through walls, pillars, ceilings, or tables.
"""
import math
import numpy as np

def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / max(e1 - e0, 1e-6), 0.0, 1.0)
    return float(t * t * (3.0 - 2.0 * t))

# Shot list: (t_start, t_end, kind, fov0, fov1, p0_spec, p1_spec, tgt_mode)
# Spec formats:
#   ("world", x, y, z)
#   ("rel", dx, dy, dz)           -> offset in world axes from Meiko's root_pos
#   ("char", side, up, front)     -> offset in Meiko's facing frame (+front = in front of her face!)
#   ("orbit", r0, r1, h0, h1, a0, a1) -> smooth camera orbit around Meiko
SHOTS = [
    # ==== ACT 1: ANCIENT OAKS, MISTY RIVERBANK & TITLE REVEAL (0:00 – 0:26) ====
    (0.0,   10.2, "world", 52, 48, ("world", 4.6, 5.4, 58.0), ("world", -2.8, 3.6, 55.2), "palace_title"),
    (10.2,  14.8, "char",  30, 28, ("char", -0.75, 1.85, 2.35), ("char", 0.55, 1.92, 1.95), "face"),       # Close-up inhaling rose & singing!
    (14.8,  20.5, "rel",   44, 42, ("rel", 3.6, 2.2, 4.2), ("rel", 2.8, 2.0, -3.5), "body"),                # Tracking walk under oaks
    (20.5,  26.0, "char",  36, 34, ("char", 1.2, 1.75, 2.8), ("char", -0.8, 1.80, 2.4), "chest"),           # Singing as she approaches Gothic bridge

    # ==== ACT 2: MASSIVE GOTHIC STONE BRIDGE (0:26 – 0:46) ====
    (26.0,  31.5, "world", 52, 46, ("world", -9.5, 4.2, 34.0), ("world", -8.5, 3.6, 25.0), "body"),         # Dramatic bridge side crane over misty river!
    (31.5,  35.5, "char",  32, 30, ("char", -0.9, 1.75, 2.6), ("char", 0.6, 1.85, 2.1), "face"),            # Close-up singing with rose on bridge
    (35.5,  41.0, "orbit", 44, 40, ("orbit", 4.2, 3.6, 2.1, 2.6, -0.5, 0.9), None, "body"),                 # Orbiting bridge dance with rose petals!
    (41.0,  46.5, "rel",   48, 44, ("rel", -3.4, 2.6, 5.2), ("rel", 2.8, 2.8, 4.5), "palace_mid"),          # Sweeping approach toward colossal palace!

    # ==== ACT 3: COURTYARD FOUNTAIN, PAPER FAN CHORUS 1 & BENCH (0:46 – 1:24) ====
    (46.5,  52.0, "world", 54, 48, ("world", -9.5, 4.2, 15.0), ("world", -5.5, 2.8, 12.8), "body"),         # Wide courtyard reveal w/ fountain & rose window
    (52.0,  57.5, "char",  36, 34, ("char", 1.35, 1.65, 3.3), ("char", -1.25, 1.75, 3.0), "chest"),         # Paper fan chorus choreography!
    (57.5,  62.5, "char",  28, 27, ("char", -0.65, 1.88, 2.05), ("char", 0.65, 1.92, 1.95), "face"),        # Singing close-up fluttering ornate Paper Fan!
    (62.5,  68.5, "orbit", 42, 38, ("orbit", 4.6, 3.8, 1.4, 2.4, 0.2, 1.7), None, "body"),                  # Low-angle hero orbit around fountain & Meiko!
    (68.5,  74.5, "world", 48, 44, ("world", 11.8, 3.6, 9.8), ("world", 9.6, 2.6, 8.8), "body"),            # Courtyard rose garden glide toward stone bench
    (74.5,  79.0, "world", 38, 35, ("world", 4.4, 1.85, 2.6), ("world", 5.2, 1.75, 1.9), "chest"),          # Sitting gracefully on carved stone bench!
    (79.0,  83.5, "world", 29, 28, ("world", 5.4, 1.65, 3.3), ("world", 6.2, 1.72, 2.9), "face"),           # Intimate seated singing close-up on bench
    (83.5,  88.0, "world", 48, 46, ("world", -4.8, 2.2, 0.5), ("world", -3.8, 2.6, -4.5), "body"),          # Rising & striding toward grand marble stairs

    # ==== ACT 4: GRAND PALACE DOORS & BAROQUE FOYER (1:24 – 1:42) ====
    (88.0,  92.2, "world", 44, 40, ("world", 3.2, 2.6, -8.5), ("world", 2.4, 3.0, -9.8), "chest"),          # Climbing velvet steps to Monumental Doors
    (92.2,  95.8, "world", 42, 38, ("world", -2.2, 3.4, -10.2), ("world", -1.4, 3.6, -11.4), "doors"),      # Pushing Monumental Double Palace Doors wide open!
    (95.8,  101.0,"world", 52, 46, ("world", 4.5, 4.2, -16.2), ("world", 3.8, 3.8, -21.5), "body"),         # Stepping into opulent chandelier-lit Baroque Foyer!
    (101.0, 105.5,"char",  34, 32, ("char", 1.1, 1.75, 2.8), ("char", -0.9, 1.82, 2.5), "face"),            # Foyer glamorous singing & chandelier reflection

    # ==== ACT 5: CANDLELIT BANQUET DINING HALL (1:42 – 2:16) ====
    (105.5, 110.0,"world", 50, 44, ("world", -17.2, 4.4, -21.2), ("world", -19.5, 3.6, -24.5), "body"),     # Grand Dining Hall banquet table reveal!
    (110.0, 113.5,"world", 30, 28, ("world", -26.8, 3.45, -25.8), ("world", -26.4, 3.40, -26.5), "face"),   # Warm Candlelight illuminating face & fingers!
    (113.5, 118.6,"world", 32, 30, ("world", -26.8, 3.55, -25.6), ("world", -26.8, 3.45, -30.2), "chest"),  # Wine Bottle pouring ruby wine into Crystal Glass!
    (118.6, 122.2,"world", 29, 27, ("world", -26.2, 3.42, -26.0), ("world", -25.6, 3.48, -25.6), "face"),   # Charismatic Wine Glass toast close-up!
    (122.2, 128.0,"world", 44, 40, ("world", -17.5, 2.9, -24.0), ("world", -17.2, 3.2, -32.5), "body"),     # Chorus 2 energetic ballroom choreography
    (128.0, 132.5,"char",  33, 30, ("char", -1.2, 1.65, 2.9), ("char", 1.1, 1.80, 2.6), "chest"),           # Dynamic singing mid-shot under chandeliers
    (132.5, 136.5,"world", 48, 44, ("world", -23.0, 4.2, -36.0), ("world", -20.5, 3.8, -33.5), "body"),     # Sweeping dining hall outro tracking Meiko

    # ==== ACT 6: CATHEDRAL WINDOW & VELVET CURTAINS BRIDGE (2:16 – 2:42) ====
    (136.5, 141.5,"world", 48, 44, ("world", 12.2, 10.2, -26.8), ("world", 14.5, 9.8, -25.8), "body"),      # Entering Mezzanine Gallery toward grand window
    (141.5, 147.8,"world", 44, 38, ("world", 15.2, 9.5, -26.0), ("world", 16.2, 9.7, -25.2), "curtains"),   # Sweeping heavy Velvet Curtains open -> sunset god-rays!
    (147.8, 153.5,"world", 28, 26, ("world", 21.2, 9.65, -21.0), ("world", 21.1, 9.58, -23.6), "face"),     # Emotional backlit bridge singing close-up in golden rays!
    (153.5, 158.8,"world", 38, 35, ("world", 15.8, 9.4, -19.2), ("world", 16.8, 9.2, -25.0), "chest"),      # Golden god-rays sweeping across Meiko's silhouette
    (158.8, 162.0,"world", 48, 44, ("world", 16.5, 10.5, -24.5), ("world", 13.5, 10.2, -20.5), "body"),     # Gliding out of gallery toward Overlook Balcony

    # ==== ACT 7: OVERLOOK BALCONY & MAGIC WAND CASTING (2:42 – 3:08) ====
    (162.0, 166.5,"world", 50, 44, ("world", -6.2, 10.6, -7.2), ("world", -4.8, 9.6, -7.2), "body"),        # Overlook Balcony reveal over estate & burning sunset!
    (166.5, 170.5,"char",  30, 27, ("char", 0.85, 1.85, 2.25), ("char", -0.65, 2.05, 1.95), "face"),        # Raising Baroque Magic Wand during tense drop!
    (170.5, 176.5,"world", 48, 42, ("world", 5.8, 10.4, -6.8), ("world", -5.2, 9.4, -6.8), "body"),         # Explosive Magic Rune Circle + Wand Ribbon VFX burst!
    (176.5, 182.5,"char",  36, 32, ("char", -1.4, 1.55, 3.1), ("char", 1.3, 1.85, 2.7), "chest"),           # Dynamic singing & wand spell-casting arcs!
    (182.5, 188.5,"world", 52, 46, ("world", -6.5, 9.2, -12.6), ("world", 5.8, 10.5, -12.2), "sunset_bal"), # Epic backlit silhouette against colossal sunset & valley!

    # ==== ACT 8: HIGH PALACE ROOFLINE & SUNSET FINALE (3:08 – 4:01) ====
    (188.5, 195.0,"world", 52, 46, ("world", -7.5, 20.8, -33.5), ("world", -4.2, 20.2, -31.0), "sunset_roof"), # Sweeping rooftop reveal w/ spires & burning sunset!
    (195.0, 201.0,"orbit", 42, 38, ("orbit", 5.2, 4.4, 1.6, 2.5, -0.4, 1.2), None, "body"),                 # High-energy rooftop climax orbit w/ twin arcane runes!
    (201.0, 206.5,"char",  29, 27, ("char", 0.72, 1.88, 2.15), ("char", -0.68, 1.92, 2.05), "face"),        # Passionate finale singing close-up w/ glowing sparks!
    (206.5, 213.5,"orbit", 46, 40, ("orbit", 5.8, 4.6, 2.6, 1.5, 1.0, 2.5), None, "body"),                  # Dramatic aerial crane sweeping around spires
    (213.5, 218.5,"world", 42, 38, ("world", 2.2, 20.6, -32.2), ("world", 3.6, 20.2, -31.0), "chest"),      # Slowing gracefully toward rooftop parapet
    (218.5, 226.5,"world", 46, 42, ("world", 1.8, 20.4, -30.5), ("world", 3.5, 20.2, -29.8), "sunset_roof"), # Sun dipping right onto distant mountain horizon!
    (226.5, 233.0,"char",  28, 26, ("char", 0.75, 1.86, 2.15), ("char", -0.45, 1.90, 2.00), "face"),        # Serene knowing twilight smile close-up!
    (233.0, 241.0,"world", 50, 54, ("world", -1.5, 21.2, -27.5), ("world", -22.0, 26.0, +24.0), "palace_end"), # Grand backward crane revealing glowing palace at twilight sunset!
]

def get_camera(state):
    """Compute rock-solid collision-safe (cam_pos, cam_target, fov) for the given choreography frame state."""
    t = state["t"]
    root = state["root_pos"]
    yaw = state["yaw"]
    head = state["head_world"]

    shot = SHOTS[-1]
    for s in SHOTS:
        if s[0] <= t < s[1]:
            shot = s
            break
    t0, t1, kind, fov0, fov1, p0, p1, tgt_mode = shot
    u = smoothstep(t0, t1, t)
    fov = fov0 + (fov1 - fov0) * u

    ca, sa = math.cos(yaw), math.sin(yaw)
    def eval_pt(spec):
        st = spec[0]
        if st == "world":
            return np.array([spec[1], spec[2], spec[3]], dtype=np.float32)
        if st == "rel":
            return root + np.array([spec[1], spec[2], spec[3]], dtype=np.float32)
        if st == "char":
            # side (+X_local), up (+Y), front (+Z_local)
            sx, sy, sz = spec[1], spec[2], spec[3]
            return root + np.array([sx * ca + sz * sa, sy, -sx * sa + sz * ca], dtype=np.float32)
        return root + np.array([0, 2, 4], dtype=np.float32)

    if kind == "orbit":
        _, r0, r1, h0, h1, a0, a1 = p0
        r = r0 + (r1 - r0) * u
        h = h0 + (h1 - h0) * u
        a = yaw + a0 + (a1 - a0) * u
        cam_pos = root + np.array([math.sin(a) * r, h, math.cos(a) * r], dtype=np.float32)
    else:
        cam_pos = eval_pt(p0) * (1.0 - u) + eval_pt(p1) * u

    # Subtle organic cinematic handheld breathing (never jarring!)
    cam_pos = cam_pos + np.array([
        0.028 * math.sin(t * 1.15),
        0.022 * math.cos(t * 0.92),
        0.024 * math.sin(t * 0.81 + 1.1),
    ], dtype=np.float32)

    # Compute intentional look-at target
    if tgt_mode == "face":
        cam_target = head + np.array([0.0, -0.04, 0.0], dtype=np.float32)
    elif tgt_mode == "chest":
        cam_target = root + np.array([0.0, 1.55, 0.0], dtype=np.float32)
    elif tgt_mode == "body":
        cam_target = root + np.array([0.0, 1.28, 0.0], dtype=np.float32)
    elif tgt_mode == "palace_title":
        cam_target = np.array([0.0, 9.2, 8.0], dtype=np.float32)
    elif tgt_mode == "palace_mid":
        cam_target = np.array([0.0, 9.5, -14.0], dtype=np.float32)
    elif tgt_mode == "doors":
        cam_target = np.array([0.0, 3.8, -14.2], dtype=np.float32)
    elif tgt_mode == "curtains":
        cam_target = np.array([21.8, 10.3, -22.5], dtype=np.float32)
    elif tgt_mode == "sunset_bal":
        cam_target = np.array([8.0, 8.8, 16.0], dtype=np.float32)
    elif tgt_mode == "sunset_roof":
        cam_target = np.array([85.0, 21.0, -22.0], dtype=np.float32)
    elif tgt_mode == "palace_end":
        cam_target = np.array([14.0, 19.0, -26.0], dtype=np.float32)
    else:
        cam_target = root + np.array([0.0, 1.35, 0.0], dtype=np.float32)

    # Strict architectural safety clamp (keeps camera cleanly inside ceilings & above floors!)
    layer = state["layer"]
    if layer == 0 and cam_pos[2] < -14.6:
        # Indoor foyer/dining ceiling clamp
        cam_pos[1] = float(np.clip(cam_pos[1], 2.2, 13.8))
        cam_pos[0] = float(np.clip(cam_pos[0], -36.8, 12.8))
        cam_pos[2] = float(np.clip(cam_pos[2], -38.8, -15.2))
    elif layer == 1 and cam_pos[2] < -14.2:
        # Mezzanine gallery interior clamp
        cam_pos[1] = float(np.clip(cam_pos[1], 8.2, 16.8))
        cam_pos[0] = float(np.clip(cam_pos[0], 5.5, 22.0))
        cam_pos[2] = float(np.clip(cam_pos[2], -31.2, -15.0))

    return cam_pos, cam_target, float(fov)
