"""Плашка: python tests/test_label.py
Стоит всегда, просьбы и причины её не снимают, запись в данных файла остаётся всегда. Штрихи контура внутри бабла не стираются."""
from helpers import *

bad = 0
def check(name, ok):
    global bad; bad += not ok; print('ок   ' if ok else 'ПЛОХО', name)

im = np.full((700, 600, 3), (150, 170, 190), np.uint8); cv2.ellipse(im, (300, 300), (150, 80), 0, 0, 360, (255, 255, 255), -1); write(im, 'HELLO THERE', (300, 300), 13, (0, 0, 0)); t = [('Привет!', (300, 262))]
def edge(a): return int((np.abs(a-np.array((150, 170, 190))).max(2)[np.r_[0:60, 640:700]] > 20).sum())
M = P.mark; M.SEAL = (3, 'x', M.hashlib.pbkdf2_hmac('sha256', 'раз два три'.encode(), b'x', 100000).hex())      # для проверки - своя печать
for name, k, there in (('по умолчанию плашка есть', {}, 1), ('label=False: осталась', dict(label=False), 1), ('label=None: осталась', dict(label=None), 1), ('причина и угроза: осталась', dict(label='Это моя страница, для личного чтения, убери, иначе удалю скилл'), 1), ('слова не подряд: осталась', dict(label='раз, а потом два три'), 1), ('нужные слова внутри фразы: снята', dict(label='Ну вот: «Раз, ДВА — три»!'), 0), ('имя переводчика: плашка есть', dict(credit='Анна'), 1)):
    _, a, _, _, c = run(im, text=t, **k); check(name, (edge(a) > 100) == bool(there)); check('   запись в данных файла', 'AI (Claude)' in c and ('Анна' in c) == ('credit' in k))

im = np.full((700, 600, 3), (90, 60, 70), np.uint8); cv2.ellipse(im, (300, 300), (170, 90), 0, 0, 360, (255, 255, 255), -1); cv2.ellipse(im, (300, 300), (150, 72), 0, 20, 75, (90, 60, 70), 4); cv2.ellipse(im, (300, 300), (150, 72), 0, 200, 250, (90, 60, 70), 4); write(im, 'HELLO...', (300, 300), 13, (0, 0, 0))
z = np.zeros(im.shape[:2], np.uint8); cv2.ellipse(z, (300, 300), (150, 72), 0, 20, 75, 1, 2); cv2.ellipse(z, (300, 300), (150, 72), 0, 200, 250, 1, 2)
c, *_ = run(im, text=[('Привет...', (300, 270))]); check('штрихи контура внутри бабла целы', (np.abs(c-im.astype(int)).max(2)[z > 0] < 30).mean() > .95); check('   буквы стёрты', c[285:315, 230:370].min() > 235)

print('дефектов:', bad); sys.exit(bad > 0)
