"""Time-of-day / environment / grade parameters for 'Sparkling Spirit' (late golden hour -> blood-orange sunset -> dusk). Dark-fantasy re-grade: heavier cloud, ground mist, crushed teal shadows."""
import numpy as np
E = np.array([-10, -5, -3, 0, 3, 8, 14, 24.0])
def _k(rows): return np.array(rows, float)
SUN = _k([(0, 0, 0), (0, 0, 0), (0.05, 0.02, 0.03), (2.2, 0.8, 0.3), (3.4, 1.5, 0.6), (3.7, 2.2, 1.1), (3.6, 2.7, 1.8), (3.4, 2.9, 2.3)])
ZEN = _k([(0.015, 0.02, 0.06), (0.03, 0.04, 0.12), (0.05, 0.06, 0.18), (0.08, 0.11, 0.30), (0.09, 0.15, 0.38), (0.10, 0.20, 0.45), (0.11, 0.24, 0.50), (0.07, 0.17, 0.42)])
HOR = _k([(0.07, 0.05, 0.12), (0.22, 0.10, 0.20), (0.55, 0.22, 0.30), (1.25, 0.50, 0.25), (1.25, 0.58, 0.30), (1.1, 0.66, 0.40), (1.0, 0.74, 0.54), (0.80, 0.58, 0.44)])
GLOW = _k([(0, 0, 0), (0.1, 0.03, 0.06), (0.4, 0.1, 0.15), (2.2, 0.8, 0.3), (2.2, 0.9, 0.35), (1.9, 1.1, 0.5), (1.6, 1.1, 0.6), (1.5, 1.1, 0.7)])
CLIT = _k([(0.1, 0.08, 0.15), (0.35, 0.15, 0.3), (0.9, 0.35, 0.5), (3.0, 1.1, 0.55), (3.0, 1.3, 0.65), (2.8, 1.7, 1.0), (2.6, 1.9, 1.2), (2.4, 1.9, 1.4)])
CSHD = _k([(0.03, 0.03, 0.07), (0.07, 0.06, 0.14), (0.2, 0.12, 0.25), (0.45, 0.25, 0.38), (0.45, 0.28, 0.40), (0.45, 0.33, 0.45), (0.45, 0.40, 0.52), (0.45, 0.42, 0.55)])
# ---- Sparkling Spirit re-grade: sootier sky, hotter horizon, storm-bellied clouds
SUN = SUN * np.array([0.86, 0.80, 0.70])
ZEN = ZEN * np.array([0.72, 0.74, 0.92])
HOR = HOR * np.array([1.05, 0.86, 0.72])
CLIT = CLIT * np.array([1.0, 0.82, 0.66])
CSHD = CSHD * np.array([0.55, 0.50, 0.70])
def lerp(tab, e): return np.array([np.interp(e, E, tab[:, i]) for i in range(3)])
def sun_elev(t): return 22.0 - 0.115 * t
def sun_dir(t):
    e = np.radians(sun_elev(t)); az = np.radians(195 - 0.06 * t)   # azimuth: from +z rotating towards -x (west) ; 270 = west
    az = np.radians(262 - 0.02 * t)
    return np.array([np.cos(e) * -np.sin(np.radians(262 - 270) * 0 + (az - np.pi / 2) + np.pi / 2) * 0 - np.cos(e) * 0.9659, np.sin(e), -np.cos(e) * 0.2588])
def env(t, inside=0.0, cloud_off=None):
    e = sun_elev(t); sd = sun_dir(t); zen, hor = lerp(ZEN, e), lerp(HOR, e); sun = lerp(SUN, e)
    dusk = float(np.clip((8 - e) / 14, 0, 1))
    amb_sky = (zen * 2.5 + hor * 0.62 + 0.012) * (1 - 0.0) ; amb_gnd = np.array([0.16, 0.13, 0.11]) * (0.35 + 0.65 * min(1, sun[1] / 2)) + hor * 0.06
    k = 1.0 - 0.8 * inside
    p = dict(P_SUNDIR=sd, P_SUNCOL=sun, P_AMBSKY=amb_sky * k, P_AMBGND=amb_gnd * k, P_AMBINT=np.array([0.20, 0.15, 0.13]) * (0.7 + 1.3 * inside) + 0.03,
             P_FOGCOL=hor * 0.46 + zen * 0.55 + 0.02, P_FOGDENS=0.0034 * (1 - 0.45 * inside), P_FOGFALL=0.028, P_FOGBASE=-6.0, P_FOGSUN=1.2,
             P_SKYZEN=zen, P_SKYHOR=hor, P_SKYGLOW=lerp(GLOW, e), P_CLOUDLIT=lerp(CLIT, e), P_CLOUDSHD=lerp(CSHD, e), P_CLOUDCOV=0.90,
             P_CLOUDOFF=[t * 0.0006, t * 0.00035], P_STARS=float(np.clip((-1.5 - e) / 5, 0, 1)), P_TIME=t, P_WATER=zen * 0.5 + hor * 0.08 + 0.004)
    return p
def grade(t):
    e = sun_elev(t)
    return dict(P_BLOOM=0.62, P_BLOOMTH=0.9, P_EXPO=0.92, P_VIG=0.42, P_SAT=1.06, P_CONTR=1.22, P_LIFT=[0.004, 0.012, 0.030], P_GAIN=[1.08, 0.98, 0.90], P_FADE=1.0, P_GODRAY=0.5)
