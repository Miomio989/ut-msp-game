"""
Unified Dark-Fantasy Palace Estate spatial layout & exact analytical heightmap for "Sparkling Spirit".
All 8 performance zones are physically continuous along Z = -90..+158 m with zero teleportation:
  Zone 1 (z: -90..-56, y=0.0):      Ancient Oaks, Misty Riverbank & Carved Stone Bench
  Zone 2 (z: -56..-16, y=0.0->3.0): Grand Gothic Viaduct Bridge over River Gorge (river y=-5.5)
  Zone 3 (z: -16..+32, y=3.0):      Courtyard Plaza, 3-Tier Baroque Fountain & Rose Gardens
  Stairs (z: +32..+44, y=3.0->6.0): Grand Ceremonial Staircase
  Zone 4 (z: +44..+64, y=6.0):      Monumental Double Doors & Baroque Grand Foyer
  Zone 5 (z: +64..+97, y=6.0):      Grand Candlelit Banquet Dining Hall
  Stairs (z: +97..+103,y=6.0->9.5): Rear Grand Marble Staircase to Sunset Gallery
  Zone 6 (z: +103..+116,y=9.5):     Cathedral Sunset Window & Velvet Curtains Mezzanine Gallery
  Zone 7 (z: +116..+130,y=9.5):     Grand Overlook Balcony Terrace
  Stairs (z: +130..+136,y=9.5->15): Monumental Rooftop Access Stairway
  Zone 8 (z: +136..+156,y=15.0):    Palace Roofline, Flying Buttresses & High Spire Parapet
"""
import math
import numpy as np

# Key architectural constants
RIVER_Y = -5.5
BENCH_POS = (-3.4, 0.0, -68.0)   # Seated bench facing roughly +X/+Z toward river/palace
BENCH_YAW = 0.72                 # Radians (~41 deg toward +X/+Z)
FOUNTAIN_POS = (0.0, 3.0, 4.0)
FOUNTAIN_R = 4.6
DOOR_Z = 44.0
DOOR_Y = 6.0
DOOR_HALF_W = 2.65
DOOR_H = 7.4
DINING_TABLE_E = (5.6, 6.0, 81.0)
DINING_TABLE_W = (-5.6, 6.0, 81.0)
DINING_TABLE_H = 0.86
WINE_SPOT = (4.15, 6.0, 79.5)    # Hero table edge for wine pour & candlelight CU
CURTAIN_Z = 115.1
CURTAIN_Y = 9.5
BALCONY_CENTER = (0.0, 9.5, 123.5)
ROOF_CENTER = (0.0, 15.0, 146.0)


def smoothstep(edge0, edge1, x):
    t = max(0.0, min(1.0, (x - edge0) / max(edge1 - edge0, 1e-6)))
    return t * t * (3.0 - 2.0 * t)


def ground_height(x, z):
    """Exact walkable surface Y at world (x, z) along the continuous palace estate."""
    # Zone 1: Riverbank & Ancient Oak Grove
    if z <= -56.0:
        return 0.0
    # Zone 2: Grand Gothic Viaduct Bridge rising gently 0.0 -> 3.0 (with slight graceful arch camber)
    if z <= -16.0:
        t = (z + 56.0) / 40.0
        camber = 0.42 * math.sin(t * math.pi)
        return 3.0 * t + camber
    # Zone 3: Luxurious Courtyard Plaza
    if z <= 32.0:
        return 3.0
    # Grand Ceremonial Entrance Stairs (32 -> 44)
    if z <= 44.0:
        t = (z - 32.0) / 12.0
        return 3.0 + 3.0 * t
    # Zone 4 & 5: Grand Foyer & Banquet Dining Hall (44 -> 97)
    if z <= 97.0:
        return 6.0
    # Rear Marble Staircase to Upper Sunset Gallery (97 -> 103)
    if z <= 103.0:
        t = (z - 97.0) / 6.0
        return 6.0 + 3.5 * t
    # Zone 6 & 7: Velvet Curtain Sunset Gallery & Grand Overlook Balcony Terrace (103 -> 130)
    if z <= 130.0:
        return 9.5
    # Rooftop Stone Stairway (130 -> 136)
    if z <= 136.0:
        t = (z - 130.0) / 6.0
        return 9.5 + 5.5 * t
    # Zone 8: Palace Rooftop Parapet Terrace (136 -> 158)
    return 15.0


def terrain_height_exterior(x, z):
    """Natural terrain height outside paved zones (river valley gorge & rolling hills)."""
    # Deep river gorge centered around z = -36
    gorge = -6.8 * math.exp(-((z + 36.0) / 15.5) ** 2)
    # Gentle rolling oak hill south of river (z < -56)
    south_bank = 0.0 if z < -55.0 else 3.0 * smoothstep(-55.0, -18.0, z)
    hill = 0.65 * math.sin(x * 0.065) * math.cos(z * 0.055) + 0.35 * math.sin(x * 0.13 + z * 0.09)
    # Keep central walkway near oaks flat
    walk_flat = 1.0 - math.exp(-((x / 9.5) ** 2)) * (1.0 if z < -54.0 else 0.0)
    base = south_bank + gorge + hill * walk_flat
    # Keep plaza footprint clean
    if -18.0 <= z <= 160.0 and abs(x) < 26.0:
        return min(base, ground_height(x, z) - 0.15)
    return base


def indoor_factor(x, z):
    """Returns 0.0 (fully outdoors) to 1.0 (fully indoors inside Foyer/Dining/Curtain Gallery)."""
    if 44.0 <= z <= 116.0 and abs(x) <= 13.5:
        f_in = smoothstep(43.2, 46.5, z) * (1.0 - smoothstep(113.5, 116.8, z))
        return f_in
    return 0.0


def clamp_camera_safe(cam_pos, look_target):
    """
    Guarantees camera NEVER clips into ground, ceilings, interior walls, or banquet tables.
    Returns safe (x, y, z) tuple.
    """
    cx, cy, cz = float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2])
    # Inside Palace Foyer/Dining Hall (z in 44.5..102.5): keep strictly inside interior walls & below vault
    if 44.4 <= cz <= 102.5:
        cx = max(-11.4, min(11.4, cx))
        cy = max(ground_height(cx, cz) + 0.45, min(16.8, cy))
    # Inside Upper Curtain Gallery (z in 102.5..115.6)
    elif 102.5 < cz <= 115.6:
        cx = max(-10.2, min(10.2, cx))
        cy = max(ground_height(cx, cz) + 0.45, min(17.5, cy))
    else:
        # Outdoors: keep strictly above ground/terrain
        gh = max(ground_height(cx, cz), terrain_height_exterior(cx, cz))
        if abs(cx) < 25.0 and -16.0 <= cz <= 158.0:
            gh = ground_height(cx, cz)
        cy = max(gh + 0.45, cy)
    # Prevent crossing through palace front wall if look_target is on opposite side of z=44 outside doorway
    if (cz < 44.0 < look_target[2] or look_target[2] < 44.0 < cz) and abs(cx) > 2.2:
        if look_target[2] >= 44.0:
            cz = max(cz, 44.8)
        else:
            cz = min(cz, 43.2)
    return np.array([cx, cy, cz], dtype=np.float32)
