"""Title card 'Sparkling Spirit' (1280x720 RGBA) - gold gradient lettering with glow and ornaments."""
import numpy as np, os, glob, subprocess
from PIL import Image, ImageDraw, ImageFont, ImageFilter
def find_font():
    p = '/tmp/work/CinzelDecorative-Bold.ttf'
    if not os.path.exists(p) or os.path.getsize(p) < 20000:
        subprocess.run(['curl', '-sL', '-o', p, 'https://github.com/google/fonts/raw/main/ofl/cinzeldecorative/CinzelDecorative-Bold.ttf'])
    if os.path.exists(p) and os.path.getsize(p) > 20000: return p
    c = glob.glob('/usr/share/fonts/**/*Serif*Bold*.ttf', recursive=True) + glob.glob('/usr/share/fonts/**/*.ttf', recursive=True); return c[0]
W, H = 1280, 720; fp = find_font(); big = ImageFont.truetype(fp, 112); small = ImageFont.truetype(fp.replace('Decorative-Bold', '-Bold') if os.path.exists(fp.replace('Decorative-Bold', '-Bold')) else fp, 26)
img = Image.new('RGBA', (W, H), (0, 0, 0, 0))
shade = Image.new('L', (W, H), 0); ImageDraw.Draw(shade).ellipse([140, 190, W - 140, 480], fill=120); shade = shade.filter(ImageFilter.GaussianBlur(80)); img.paste(Image.new('RGBA', (W, H), (8, 4, 14, 255)), (0, 0), shade)
txt = 'Sparkling Spirit'; mask = Image.new('L', (W, H), 0); d = ImageDraw.Draw(mask); bb = d.textbbox((0, 0), txt, font=big); tx = (W - (bb[2] - bb[0])) // 2 - bb[0]; ty = 262 - bb[1]; d.text((tx, ty), txt, font=big, fill=255)
glow = mask.filter(ImageFilter.GaussianBlur(16)); img.paste(Image.new('RGBA', (W, H), (255, 150, 70, 255)), (0, 0), glow.point(lambda v: int(v * 0.75)))
y0, y1 = ty + bb[1], ty + bb[3]; grad = np.zeros((H, W, 4), np.uint8)
for y in range(H):
    k = np.clip((y - y0) / max(y1 - y0, 1), 0, 1); c = np.array([255, 240, 190]) * (1 - k) + np.array([205, 140, 55]) * k; grad[y, :, :3] = c; grad[y, :, 3] = 255
img.paste(Image.fromarray(grad, 'RGBA'), (0, 0), mask)
dr = ImageDraw.Draw(img); sub = 'M E I K O   ·   A   M U S I C   V I D E O'; sb = dr.textbbox((0, 0), sub, font=small); sx = (W - (sb[2] - sb[0])) // 2; sy = 420
dr.text((sx, sy), sub, font=small, fill=(235, 205, 150, 235))
for side in (-1, 1):
    x = W // 2 + side * 330; dr.line([(x, sy + 16), (x + side * 150, sy + 16)], fill=(220, 175, 90, 220), width=2); dr.polygon([(x - side * 8, sy + 16), (x, sy + 9), (x + side * 8, sy + 16), (x, sy + 23)], fill=(235, 190, 100, 240))
def star(cx, cy, r, col):
    pts = []
    for i in range(8):
        a = i * np.pi / 4 - np.pi / 2; rr = r if i % 2 == 0 else r * 0.16
        pts.append((cx + rr * np.cos(a) * (1.0 if i % 4 == 0 else 0.55), cy + rr * np.sin(a) * (1.0 if i % 4 == 0 else 0.55)))
    dr.polygon(pts, fill=col)
sg = Image.new('RGBA', (W, H), (0, 0, 0, 0)); dr2 = ImageDraw.Draw(sg)
for (cx, cy, r) in [(W // 2 + 372, 232, 34), (W // 2 - 395, 300, 22), (W // 2 + 410, 330, 16), (W // 2 - 350, 215, 14), (W // 2 + 120, 190, 12)]:
    for k, (rm, al) in enumerate([(1.9, 60), (1.3, 110), (1.0, 255)]):
        pts = []
        for i in range(8):
            a = i * np.pi / 4 - np.pi / 2; rr = r * rm if i % 2 == 0 else r * rm * 0.16
            pts.append((cx + rr * np.cos(a) * (1.0 if i % 4 == 0 else 0.55), cy + rr * np.sin(a) * (1.0 if i % 4 == 0 else 0.55)))
        dr2.polygon(pts, fill=(255, 236, 190, al))
img = Image.alpha_composite(img, sg.filter(ImageFilter.GaussianBlur(1.2)))
img.save('/tmp/work/title.png'); print('title ok', fp)
