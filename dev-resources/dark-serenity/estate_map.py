"""
Unified spatial map, exact analytical ground elevation, prop anchors, dynamic lights,
and dusk-to-sunset lighting progression for the "Dark Serenity" Dark Fantasy Palace Estate.
"""
import math
import numpy as np

# Key prop / architectural anchor coordinates
FOUNTAIN_POS = (0.0, 0.0, 2.0)
BENCH_POS = (7.4, 0.0, 5.2)          # Stone bench in courtyard facing fountain/palace
BENCH_YAW = -2.35                    # Facing toward (-X, -Z)
DOORS_Z = -14.2                      # Grand double palace doors plane (y = 1.6..8.6)
DOORS_Y = 1.6
DOOR_HALF_W = 2.35
DINING_TABLE_POS = (-26.5, 1.6, -29.5)  # Long banquet table center (len 14 along Z)
WINE_PICKUP_POS = (-25.4, 2.82, -28.0)  # Wine bottle & glass on right edge of banquet table
CURTAIN_WIN_POS = (22.2, 7.6, -22.5)    # Tall arched cathedral sunset window on East Mezzanine (+X)
BALCONY_CENTER = (0.0, 7.6, -9.8)       # Overlook terrace jutting over courtyard
ROOF_CENTER = (0.0, 18.5, -31.0)        # High Gothic spire rooftop parapet

def ground_height(x: float, z: float, layer: int = 0) -> float:
    """
    Exact analytical walkable floor elevation so Meiko's heels kiss the floor with 0.000 drift.
    layer=0: main ground / bridge / courtyard / stairs / foyer / dining hall
    layer=1: upper mezzanine gallery & overlook balcony terrace (y = 7.6)
    layer=2: high palace roofline parapet (y = 18.5)
    """
    if layer == 2:
        return 18.5
    if layer == 1:
        # Interior staircase ramp from foyer (z=-36, y=1.6) up to mezzanine (z=-25, y=7.6)
        if 4.0 <= x <= 12.0 and z < -25.0:
            u = np.clip((-25.0 - z) / 11.0, 0.0, 1.0)
            return float(7.6 * (1.0 - u) + 1.6 * u)
        return 7.6

    # Layer 0: riverbank -> arched Gothic bridge -> courtyard -> grand stairs -> foyer/dining
    if z > 36.0:
        return 0.0
    if 16.0 <= z <= 36.0:
        # Smooth graceful Gothic stone bridge arch
        u = (z - 16.0) / 20.0
        return float(1.15 * math.sin(math.pi * u))
    if -8.0 <= z < 16.0:
        return 0.0
    if -14.0 <= z < -8.0:
        # Monumental marble steps into the palace doors
        u = (-8.0 - z) / 6.0
        return float(1.6 * u)
    return 1.6

def sunset_state(t_sec: float, dur: float = 241.0) -> dict:
    """
    Smooth dynamic time-of-day arc:
    0:00 (u=0.0): brooding late-afternoon dark-fantasy dusk under massive storm-lit clouds, subtle cool mist
    2:15 (u=0.56): golden-amber pre-sunset rays piercing the clouds (window curtain reveal!)
    3:20 (u=0.83): blazing crimson-orange sunset sun disc touching distant cathedral mountain ridge
    3:50-4:01 (u=0.96-1.0): deep glowing twilight-crimson-violet sunset finale
    """
    u = float(np.clip(t_sec / dur, 0.0, 1.0))
    # Sun elevation sinks smoothly from 24 deg -> 1.2 deg right onto the horizon by end
    elev_deg = 22.0 * ((1.0 - u) ** 1.15) + 1.8
    azim_deg = 74.0 + 16.0 * u  # Sweeps slightly across the +X/+Z valley horizon
    el = math.radians(elev_deg)
    az = math.radians(azim_deg)
    sun_dir = np.array([
        math.cos(el) * math.sin(az),
        math.sin(el),
        math.cos(el) * math.cos(az),
    ], dtype=np.float32)
    sun_dir /= (np.linalg.norm(sun_dir) + 1e-8)

    # Interpolate sky/sun/fog color keyframes
    # Keyframes at u = [0.0, 0.42, 0.72, 0.90, 1.0]
    ks = np.array([0.0, 0.42, 0.72, 0.90, 1.0], dtype=np.float32)
    def lerp3(vals):
        arr = np.array(vals, dtype=np.float32)
        return np.array([np.interp(u, ks, arr[:, c]) for c in range(3)], dtype=np.float32)

    sun_col = lerp3([
        [1.15, 0.96, 0.88],   # 0:00 cool amber-silver breaking through heavy dusk clouds
        [1.55, 1.02, 0.65],   # 1:40 warm golden hour intensifying
        [1.95, 0.88, 0.44],   # 2:53 blazing golden-crimson sunset
        [1.85, 0.56, 0.34],   # 3:36 fiery red-orange sun dipping to ridge
        [1.10, 0.34, 0.32],   # 4:01 dying twilight embers
    ])
    sky_zenith = lerp3([
        [0.08, 0.10, 0.22],   # moody Castlevania/DMC slate-indigo zenith
        [0.10, 0.09, 0.24],
        [0.12, 0.07, 0.22],
        [0.09, 0.05, 0.18],
        [0.04, 0.03, 0.12],
    ])
    sky_horizon = lerp3([
        [0.34, 0.28, 0.42],   # misty lavender-slate dusk horizon
        [0.64, 0.36, 0.34],   # warming amber-rose horizon
        [0.98, 0.42, 0.24],   # burning amber-vermilion sunset band
        [0.86, 0.25, 0.26],   # crimson-magenta sunset glow
        [0.44, 0.14, 0.22],   # twilight crimson-violet dusk
    ])
    cloud_lit = lerp3([
        [0.58, 0.48, 0.62],
        [0.98, 0.64, 0.46],
        [1.35, 0.62, 0.38],
        [1.18, 0.38, 0.34],
        [0.65, 0.22, 0.30],
    ])
    cloud_dark = lerp3([
        [0.10, 0.11, 0.19],
        [0.14, 0.11, 0.21],
        [0.18, 0.10, 0.20],
        [0.14, 0.07, 0.17],
        [0.07, 0.04, 0.12],
    ])
    fog_col = lerp3([
        [0.18, 0.18, 0.28],   # cool dark-fantasy atmospheric mist
        [0.28, 0.20, 0.26],
        [0.36, 0.20, 0.22],
        [0.30, 0.14, 0.20],
        [0.16, 0.09, 0.16],
    ])
    hemi_sky = lerp3([
        [0.26, 0.28, 0.44],
        [0.36, 0.28, 0.40],
        [0.44, 0.26, 0.34],
        [0.34, 0.19, 0.30],
        [0.18, 0.13, 0.26],
    ])
    hemi_ground = lerp3([
        [0.12, 0.10, 0.15],
        [0.16, 0.11, 0.13],
        [0.20, 0.11, 0.11],
        [0.16, 0.08, 0.11],
        [0.09, 0.06, 0.10],
    ])
    return {
        "u": u,
        "sun_dir": sun_dir,
        "sun_col": sun_col,
        "sky_zenith": sky_zenith,
        "sky_horizon": sky_horizon,
        "cloud_lit": cloud_lit,
        "cloud_dark": cloud_dark,
        "fog_col": fog_col,
        "hemi_sky": hemi_sky,
        "hemi_ground": hemi_ground,
    }
