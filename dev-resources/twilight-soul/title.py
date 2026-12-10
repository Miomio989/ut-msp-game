"""Twilight Soul - title card (vector-ish layered typography: tracked Cinzel caps, gold gradient fill, bevel highlight, bloom)."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
W, H = 1280, 720
def tracked(draw, text, font, cx, y, track, fill):
    ws = [draw.textlength(c, font=font) for c in text]; tot = sum(ws) + track * (len(text) - 1); x = cx - tot / 2
    for c, w in zip(text, ws): draw.text((x, y), c, font=font, fill=fill); x += w + track
    return tot
try: F = ImageFont.truetype('/tmp/work/Cinzel.ttf', 112); F.set_variation_by_axes([600]); F2 = ImageFont.truetype('/tmp/work/Cinzel.ttf', 25); F2.set_variation_by_axes([500])
except Exception as e: print('font fallback', e); F = ImageFont.load_default(); F2 = F
mask = Image.new('L', (W, H), 0); d = ImageDraw.Draw(mask); tot = tracked(d, 'TWILIGHT SOUL', F, W / 2, 262, 14, 255)
m = np.asarray(mask, np.float32) / 255; yy = np.mgrid[0:H, 0:W][0].astype(np.float32); g = np.clip((yy - 262) / 130, 0, 1)[..., None]
gold = np.array([1.0, 0.93, 0.70]) * (1 - g) + np.array([0.86, 0.52, 0.20]) * g
hl = np.roll(m, 2, 0) * 0 + np.clip(m - np.roll(m, -3, 0), 0, 1)   # top-edge bevel highlight
rgb = gold * m[..., None] + hl[..., None] * np.array([1, 1, 0.9]) * 0.6
glow = np.asarray(mask.filter(ImageFilter.GaussianBlur(22)), np.float32) / 255; glow2 = np.asarray(mask.filter(ImageFilter.GaussianBlur(6)), np.float32) / 255
a = np.clip(m + glow * 0.55 + glow2 * 0.3, 0, 1); col = np.clip(rgb + (glow * 0.8)[..., None] * np.array([0.9, 0.45, 0.2]) * (1 - m[..., None]) + (glow2 * 0.5)[..., None] * np.array([1.0, 0.7, 0.4]) * (1 - m[..., None]), 0, 1)
im = Image.fromarray(np.dstack([(col * 255).astype(np.uint8), (a * 255).astype(np.uint8)]), 'RGBA'); dr = ImageDraw.Draw(im)
x0, x1 = W / 2 - tot / 2, W / 2 + tot / 2; dr.line([(x0, 408), (W / 2 - 14, 408)], fill=(235, 190, 120, 210), width=2); dr.line([(W / 2 + 14, 408), (x1, 408)], fill=(235, 190, 120, 210), width=2)
dr.polygon([(W / 2, 400), (W / 2 + 8, 408), (W / 2, 416), (W / 2 - 8, 408)], fill=(245, 205, 140, 235))
tracked(dr, 'ULTIMATE IDOL  \u00b7  MEGA STAR PRO', F2, W / 2, 430, 9, (232, 205, 170, 215))
im.save('/tmp/work/title.png'); print('title ok')
