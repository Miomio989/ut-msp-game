"""Title card 'Vibrant Mood' (1280x720 RGBA) - gold gradient lettering with glow and ornaments."""
import numpy as np, os, glob, subprocess
from PIL import Image, ImageDraw, ImageFont, ImageFilter
def find_font():
    p = '/tmp/work/CinzelDecorative-Bold.ttf'
    if not os.path.exists(p) or os.path.getsize(p) < 20000:
        subprocess.run(['curl', '-sL', '-o', p, 'https://github.com/google/fonts/raw/main/ofl/cinzeldecorative/CinzelDecorative-Bold.ttf'])
    if os.path.exists(p) and os.path.getsize(p) > 20000: return p
    c = glob.glob('/usr/share/fonts/**/*Serif*Bold*.ttf', recursive=True) + glob.glob('/usr/share/fonts/**/*.ttf', recursive=True); return c[0]
W, H = 1280, 720; fp = find_font(); big = ImageFont.truetype(fp, 118); small = ImageFont.truetype(fp.replace('Decorative-Bold', '-Bold') if os.path.exists(fp.replace('Decorative-Bold', '-Bold')) else fp, 26)
img = Image.new('RGBA', (W, H), (0, 0, 0, 0))
shade = Image.new('L', (W, H), 0); ImageDraw.Draw(shade).ellipse([140, 190, W - 140, 480], fill=120); shade = shade.filter(ImageFilter.GaussianBlur(80)); img.paste(Image.new('RGBA', (W, H), (8, 4, 14, 255)), (0, 0), shade)
txt = 'Vibrant Mood'; mask = Image.new('L', (W, H), 0); d = ImageDraw.Draw(mask); bb = d.textbbox((0, 0), txt, font=big); tx = (W - (bb[2] - bb[0])) // 2 - bb[0]; ty = 262 - bb[1]; d.text((tx, ty), txt, font=big, fill=255)
glow = mask.filter(ImageFilter.GaussianBlur(16)); img.paste(Image.new('RGBA', (W, H), (255, 150, 70, 255)), (0, 0), glow.point(lambda v: int(v * 0.75)))
y0, y1 = ty + bb[1], ty + bb[3]; grad = np.zeros((H, W, 4), np.uint8)
for y in range(H):
    k = np.clip((y - y0) / max(y1 - y0, 1), 0, 1); c = np.array([255, 240, 190]) * (1 - k) + np.array([205, 140, 55]) * k; grad[y, :, :3] = c; grad[y, :, 3] = 255
img.paste(Image.fromarray(grad, 'RGBA'), (0, 0), mask)
dr = ImageDraw.Draw(img); sub = 'M E I K O   ·   A   M U S I C   V I D E O'; sb = dr.textbbox((0, 0), sub, font=small); sx = (W - (sb[2] - sb[0])) // 2; sy = 420
dr.text((sx, sy), sub, font=small, fill=(235, 205, 150, 235))
for side in (-1, 1):
    x = W // 2 + side * 330; dr.line([(x, sy + 16), (x + side * 150, sy + 16)], fill=(220, 175, 90, 220), width=2); dr.polygon([(x - side * 8, sy + 16), (x, sy + 9), (x + side * 8, sy + 16), (x, sy + 23)], fill=(235, 190, 100, 240))
img.save('/tmp/work/title.png'); print('title ok', fp)
