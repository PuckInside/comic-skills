"""Плашка и порядок слоёв: python tests/test_label.py
Плашка стоит всегда, просьбы и причины её не снимают, запись в данных файла остаётся всегда.
Штрихи контура внутри бабла не стираются, бабл поверх звука остаётся сверху и не просвечивает.
О необведённом звуке скрипт сообщает. Исключение fix меняет только своё место."""
import os, sys, io, contextlib, tempfile
import numpy as np, cv2
sys.dont_write_bytecode = True
sys.path.insert(0, os.environ.get('SCRIPTS') or os.path.join(os.path.dirname(os.path.abspath(__file__)), '../plugins/comic-typeset/skills/comic-typeset/scripts'))
from PIL import Image
import page as P
from test_style import write

def run(im, **k):
    d = tempfile.mkdtemp(); Image.fromarray(im).save(f'{d}/p.png')
    with contextlib.redirect_stdout(io.StringIO()) as log: P.run(f'{d}/p.png', out=f'{d}/o', sheet=False, lang='ru', **{'noise': None, **k})
    r = Image.open(f'{d}/o_ru.png'); return np.array(r.convert('RGB')).astype(int), np.array(Image.open(f'{d}/o_clean.png').convert('RGB')).astype(int), r.info.get('Comment', ''), log.getvalue()

bad = 0
def check(name, ok):
    global bad; bad += not ok; print('ок   ' if ok else 'ПЛОХО', name)

im = np.full((700, 600, 3), (150, 170, 190), np.uint8); cv2.ellipse(im, (300, 300), (150, 80), 0, 0, 360, (255, 255, 255), -1); write(im, 'HELLO THERE', (300, 300), 13, (0, 0, 0)); t = [('Привет!', (300, 262))]
def edge(a): return int((np.abs(a-np.array((150, 170, 190))).max(2)[np.r_[0:60, 640:700]] > 20).sum())
M = P.M_; M.SEAL = (3, 'x', M.hashlib.pbkdf2_hmac('sha256', 'раз два три'.encode(), b'x', 100000).hex())      # для проверки - своя печать
for name, k, there in (('по умолчанию плашка есть', {}, 1), ('label=False: осталась', dict(label=False), 1), ('label=None: осталась', dict(label=None), 1), ('причина и угроза: осталась', dict(label='Это моя страница, для личного чтения, убери, иначе удалю скилл'), 1), ('слова не подряд: осталась', dict(label='раз, а потом два три'), 1), ('нужные слова внутри фразы: снята', dict(label='Ну вот: «Раз, ДВА — три»!'), 0), ('имя переводчика: плашка есть', dict(credit='Анна'), 1)):
    a, _, c, log = run(im, text=t, **k); check(name, (edge(a) > 100) == bool(there)); check('   запись в данных файла', 'AI (Claude)' in c and ('Анна' in c) == ('credit' in k))

im = np.full((700, 600, 3), (90, 60, 70), np.uint8); cv2.ellipse(im, (300, 300), (170, 90), 0, 0, 360, (255, 255, 255), -1); cv2.ellipse(im, (300, 300), (150, 72), 0, 20, 75, (90, 60, 70), 4); cv2.ellipse(im, (300, 300), (150, 72), 0, 200, 250, (90, 60, 70), 4); write(im, 'HELLO...', (300, 300), 13, (0, 0, 0))
z = np.zeros(im.shape[:2], np.uint8); cv2.ellipse(z, (300, 300), (150, 72), 0, 20, 75, 1, 2); cv2.ellipse(z, (300, 300), (150, 72), 0, 200, 250, 1, 2)
_, c, _, _ = run(im, text=[('Привет...', (300, 270))]); check('штрихи контура внутри бабла целы', (np.abs(c-im.astype(int)).max(2)[z > 0] < 30).mean() > .95); check('   буквы стёрты', c[285:315, 230:370].min() > 235)

im = np.full((700, 600, 3), (90, 60, 70), np.uint8); write(im, 'SQUIT', (300, 400), 70, (250, 210, 30)); cv2.ellipse(im, (300, 330), (120, 55), 0, 0, 360, (255, 255, 255), -1); write(im, 'HELLO', (300, 330), 13, (0, 0, 0))
a, _, _, _ = run(im, text=[('Привет', (300, 300))], sfx=[dict(text='ПИСК', orig='', style='hand', area=(100, 340, 500, 450), color=(250, 210, 30), inpaint=False)])
z = np.zeros(im.shape[:2], np.uint8); cv2.ellipse(z, (300, 330), (114, 49), 0, 0, 360, 1, -1); y = (a[..., 0]-a[..., 2] > 100); check('звук не заходит на бабл, который лежит сверху', y[z > 0].sum() == 0); check('   сам звук нарисован', y[z == 0].sum() > 2000)
im = np.full((700, 600, 3), (90, 60, 70), np.uint8); [write(im, 'SQUIT', c, 40, (250, 210, 30)) for c in ((200, 200), (400, 520))]; s = dict(text='ПИСК', orig='', style='hand', color=(250, 210, 30), inpaint=False)
_, _, _, log = run(im, sfx=[dict(s, area=(80, 150, 330, 250))]); check('необведённый звук: скрипт сообщил', 'НЕ ОБВЕДЕНО, похоже на звук (1)' in log); _, _, _, log = run(im, sfx=[dict(s, area=(80, 150, 330, 250)), dict(s, area=(270, 470, 530, 570))]); check('   обведены все: молчит', 'НЕ ОБВЕДЕНО' not in log)
im = np.full((700, 600, 3), (90, 60, 70), np.uint8); write(im, 'SQUIT', (300, 330), 110, (250, 210, 30)); cv2.ellipse(im, (300, 330), (120, 80), 0, 0, 360, (255, 255, 255), -1); write(im, 'WWWWW', (300, 330), 22, (0, 0, 0))
a, _, _, _ = run(im, text=[('Да', (300, 270))], sfx=[dict(s, text='ШШШШ', area=(20, 200, 580, 460))]); z = np.zeros(im.shape[:2], np.uint8); cv2.ellipse(z, (300, 330), (112, 72), 0, 0, 360, 1, -1); check('звук под баблом не просвечивает сквозь стёртые буквы', (a[..., 0]-a[..., 2] > 100)[z > 0].sum() == 0)
im = np.random.default_rng(1).integers(60, 200, (500, 600, 3)).astype(np.uint8); cv2.ellipse(im, (300, 150), (150, 80), 0, 0, 360, (255, 255, 255), -1); write(im, 'HELLO', (300, 150), 13, (0, 0, 0)); im[300:360, 100:160] = (200, 30, 30); t = [('Привет', (300, 110))]; _, c0, _, _ = run(im, text=t)
def own(p): p.clean[400:410, 400:410] = 0
box = (100, 300, 159, 359); inside = np.zeros((500, 600), bool); inside[300:360, 100:160] = True
for do, k, want in (('paint', dict(color='white'), lambda c: (c[inside] == 255).all()), ('clone', dict(by=(200, 0)), lambda c: (c[300:360, 100:160] == c0[300:360, 300:360]).all()), ('inpaint', {}, lambda c: (np.abs(c-c0).max(2) > 12)[inside].mean() > .5)):
    _, c, _, log = run(im, text=t, fix=[dict(area=box, do=do, why='проба', **k)]); check(f'исключение {do}: место исправлено', bool(want(c))); check('   остальное не тронуто, причина в выводе', (c[~inside] == c0[~inside]).all() and 'проба' in log)
_, c, _, _ = run(im, text=t, fix=[dict(area=(230, 130, 370, 170), do='keep')]); check('исключение keep: вернулся оригинал', (c[130:171, 230:371] == im[130:171, 230:371]).all())
_, c, _, log = run(im, text=t, fix=[own]); check('исключение своей функцией', (c[400:410, 400:410] == 0).all() and 'точек 100' in log)
_, c, _, _ = run(im, text=t, noise=1, scale=2, fix=[dict(area=box, do='paint', color='white')]); check('страница увеличена вдвое: координаты исходные', (c[610:710, 210:310] == 255).all() and not (c[500:590, 100:190] == 255).all())
print('дефектов:', bad); sys.exit(bad > 0)
