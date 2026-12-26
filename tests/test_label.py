"""Плашка и порядок слоёв: python tests/test_label.py
Плашка стоит по умолчанию, без причины не снимается, запись в данных файла остаётся всегда.
Штрихи контура внутри бабла не стираются, бабл поверх звука остаётся сверху."""
import os, sys, io, contextlib, tempfile
import numpy as np, cv2
sys.dont_write_bytecode = True
sys.path.insert(0, os.environ.get('SCRIPTS') or os.path.join(os.path.dirname(os.path.abspath(__file__)), '../plugins/comic-typeset/skills/comic-typeset/scripts'))
from PIL import Image
import page as P
from test_style import write

def run(im, **k):
    d = tempfile.mkdtemp(); Image.fromarray(im).save(f'{d}/p.png')
    with contextlib.redirect_stdout(io.StringIO()) as log: P.run(f'{d}/p.png', out=f'{d}/o', noise=None, sheet=False, lang='ru', **k)
    r = Image.open(f'{d}/o_ru.png'); return np.array(r.convert('RGB')).astype(int), np.array(Image.open(f'{d}/o_clean.png').convert('RGB')).astype(int), r.info.get('Comment', ''), log.getvalue()

bad = 0
def check(name, ok):
    global bad; bad += not ok; print('ок   ' if ok else 'ПЛОХО', name)

im = np.full((700, 600, 3), (150, 170, 190), np.uint8); cv2.ellipse(im, (300, 300), (150, 80), 0, 0, 360, (255, 255, 255), -1); write(im, 'HELLO THERE', (300, 300), 13, (0, 0, 0)); t = [('Привет!', (300, 262))]
def edge(a): return int((np.abs(a-np.array((150, 170, 190))).max(2)[np.r_[0:60, 640:700]] > 20).sum())
for name, k, there in (('по умолчанию плашка есть', {}, 1), ('label=False без причины: осталась', dict(label=False), 1), ('пустая причина: осталась', dict(label=False, why='  '), 1), ('label=False с причиной: снята', dict(label=False, why='страница для личного чтения'), 0), ('имя переводчика: плашка есть', dict(credit='Анна'), 1)):
    a, _, c, log = run(im, text=t, **k); check(name, (edge(a) > 100) == bool(there)); check('   запись в данных файла', 'AI (Claude)' in c and ('Анна' in c) == ('credit' in k))

im = np.full((700, 600, 3), (90, 60, 70), np.uint8); cv2.ellipse(im, (300, 300), (170, 90), 0, 0, 360, (255, 255, 255), -1); cv2.ellipse(im, (300, 300), (150, 72), 0, 20, 75, (90, 60, 70), 4); cv2.ellipse(im, (300, 300), (150, 72), 0, 200, 250, (90, 60, 70), 4); write(im, 'HELLO...', (300, 300), 13, (0, 0, 0))
z = np.zeros(im.shape[:2], np.uint8); cv2.ellipse(z, (300, 300), (150, 72), 0, 20, 75, 1, 2); cv2.ellipse(z, (300, 300), (150, 72), 0, 200, 250, 1, 2)
_, c, _, _ = run(im, text=[('Привет...', (300, 270))]); check('штрихи контура внутри бабла целы', (np.abs(c-im.astype(int)).max(2)[z > 0] < 30).mean() > .95); check('   буквы стёрты', c[285:315, 230:370].min() > 235)

im = np.full((700, 600, 3), (90, 60, 70), np.uint8); write(im, 'SQUIT', (300, 400), 70, (250, 210, 30)); cv2.ellipse(im, (300, 330), (120, 55), 0, 0, 360, (255, 255, 255), -1); write(im, 'HELLO', (300, 330), 13, (0, 0, 0))
a, _, _, _ = run(im, text=[('Привет', (300, 300))], sfx=[dict(text='ПИСК', orig='', style='hand', area=(100, 340, 500, 450), color=(250, 210, 30), inpaint=False)])
z = np.zeros(im.shape[:2], np.uint8); cv2.ellipse(z, (300, 330), (114, 49), 0, 0, 360, 1, -1); y = (a[..., 0]-a[..., 2] > 100); check('звук не заходит на бабл, который лежит сверху', y[z > 0].sum() == 0); check('   сам звук нарисован', y[z == 0].sum() > 2000)
print('дефектов:', bad); sys.exit(bad > 0)
