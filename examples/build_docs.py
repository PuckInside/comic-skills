"""Copies the results of the example scripts next to the originals and assembles the pictures in docs/: python examples/build_docs.py
Run make.py and make_ep06.py first. demo.gif and label.jpg are not rebuilt; hard.jpg gets only its right column."""
import glob, os
from PIL import Image, ImageDraw, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__)); DOCS = os.path.join(HERE, '../docs'); BG, W = (21, 22, 27), 2400
FONT = next((f for f in ('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 'DejaVuSans-Bold.ttf') if os.path.exists(f)), None)

def pic(name, box=None):
    p = next(p for p in (f'{HERE}/{name}.jpg', f'{HERE}/{name}.png') if os.path.exists(p)); im = Image.open(p).convert('RGB'); return im.crop(box) if box else im

def tile(im, w, badge='', r=14):
    im = im.resize((w, round(im.height*w/im.width)), Image.LANCZOS); m = Image.new('L', im.size, 0); ImageDraw.Draw(m).rounded_rectangle((0, 0, im.width-1, im.height-1), r, fill=255); o = Image.new('RGB', im.size, BG); o.paste(im, mask=m)
    if badge:
        d = ImageDraw.Draw(o); src = badge == 'EN'; d.rounded_rectangle((12, im.height-68, 102, im.height-14), 12, fill=(38, 41, 48) if src else (255, 205, 75)); d.text((57, im.height-41), badge, font=ImageFont.truetype(FONT, 30) if FONT else ImageFont.load_default(30), fill=(235, 238, 245) if src else (24, 24, 28), anchor='mm')
    return o

def grid(name, tiles, cols, pad=40, gap=30):
    w = (W-2*pad-gap*(cols-1))//cols; T = [tile(im, w, b) for im, b in tiles]; h = T[0].height; n = -(-len(T)//cols); o = Image.new('RGB', (W, 2*pad+n*h+gap*(n-1)), BG)
    for i, t in enumerate(T): o.paste(t, (pad+i % cols*(w+gap), pad+i//cols*(h+gap)))
    o.save(f'{DOCS}/{name}.jpg', quality=88)

for f in sorted(glob.glob(f'{HERE}/*/out/*.png')):
    if not f.endswith('_check.png'): Image.open(f).convert('RGB').save(os.path.join(os.path.dirname(os.path.dirname(f)), os.path.basename(f)[:-4]+'.jpg'), quality=85, comment=Image.open(f).info.get('Comment', '').encode())
b, p = 'bitwam/', 'pepper-carrot/'
grid('hero', [(pic(b+'am_original'), 'EN')]+[(pic(b+f'am_{l}'), l.upper()) for l in ('es', 'ja', 'ar', 'ru', 'ko')], 3)
grid('languages', [(pic(b+f'am_{l}'), l.upper()) for l in ('fr', 'de', 'zh')]+[(pic(b+f'al_{l}').resize(pic(b+'am_fr').size), l.upper()) for l in ('hi', 'th', 'uk')], 3)
grid('bubbles', [(pic(b+'ai_original'), 'EN'), (pic(b+'ai_ru'), 'RU'), (pic(b+'al_original').resize(pic(b+'ai_ru').size), 'EN'), (pic(b+'al_ja').resize(pic(b+'ai_ru').size), 'JA')], 2)
S = (0, 780, 1530, 2160)
grid('sounds', [(pic(p+f'page_{l}', S), b_) for l, b_ in (('original', 'EN'), ('ru', 'RU'), ('es', 'ES'), ('ja', 'JA'))], 2)
I = (380, 1850, 1130, 2130)
grid('inpaint', [(pic(p+'page_original', I), 'EN'), (pic(p+'page_clean', I), ''), (pic(p+'page_ja', I), 'JA')], 3)
A, B = pic(p+'ep06_p08_original'), pic(p+'ep06_p08_ru'); o = Image.new('RGB', (1660, 1160), (244, 244, 244))
for x, im in ((0, A), (840, B)): o.paste(im.resize((820, 1160), Image.LANCZOS), (x, 0))
o.save(f'{DOCS}/page.jpg', quality=88)
h = Image.open(f'{DOCS}/hard.jpg').convert('RGB')
for n, y in (('an', 126), ('am_b', 714), ('an_h', 1301)): h.paste(tile(pic(b+f'{n}_ru'), 754), (1606, y))
h.save(f'{DOCS}/hard.jpg', quality=88)
