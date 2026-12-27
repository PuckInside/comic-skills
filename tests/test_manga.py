"""Режим манги: python tests/test_manga.py
Рисованная страница: сросшиеся баблы делятся, текст стирается и встаёт в свою половину, непереведённое названо. При первом запуске качается модель, 95 МБ."""
from helpers import *
import manga as M

bad = 0
def check(name, ok):
    global bad; bad += not ok; print('ок   ' if ok else 'ПЛОХО', name)

im = np.full((1100, 800, 3), 190, np.uint8); cv2.rectangle(im, (30, 30), (770, 1070), K, 4); C = ((480, 260), (300, 330)); T.LANG = 'ja'
for w, c in ((3, K), (-1, W)):
    for p in C: cv2.ellipse(im, p, (120, 140), 0, 0, 360, c, w*2 if w > 0 else w, cv2.LINE_AA)
cv2.ellipse(im, (420, 800), (130, 150), 0, 0, 360, W, -1, cv2.LINE_AA); cv2.ellipse(im, (420, 800), (130, 150), 0, 0, 360, K, 3, cv2.LINE_AA)
a = Image.fromarray(im); d = ImageDraw.Draw(a); F = T._font('hand:440', 30)
for (x, y), t in zip((*C, (420, 800)), (('今日はとて', 'もいい天気'), ('一緒に海へ', '行きません'), ('それはどう', 'いう意味だ'))):
    for i, s in enumerate(t):
        for j, ch in enumerate(s):
            for f, u, _ in F.runs(ch): d.text((x+24-48*i, y-70+35*j), u, font=f, fill=K, anchor='mm')
im = np.array(a); D = tempfile.mkdtemp(); p = os.path.join(D, 'p.png'); a.save(p); T.LANG = 'ru'

with contextlib.redirect_stdout(io.StringIO()): L = M.scan(p)
at = lambda c: [i for i, q in L.items() if q.body is not None and q.body[c[1], c[0]]]
n = [at(c) for c in (*C, (420, 800))]; check('каждая надпись найдена', all(len(i) == 1 for i in n)); check('сросшиеся баблы разделены', n[0] != n[1])
if bad: print('найдено:', [(q.kind, q.box) for q in L.values()]); sys.exit(1)
o = io.StringIO()
with contextlib.redirect_stdout(o): res = M.manga(p, {n[0][0]: 'Погода отличная!', n[1][0]: 'Поехали на море?'}, out=os.path.join(D, 'p'), lang='ru')
check('непереведённая названа', 'НЕ ПЕРЕВЕДЕНО' in o.getvalue()); c = np.array(Image.open(os.path.join(D, 'p_clean.png')).convert('L')); res = np.array(res)
for (x, y), t in zip(C, ('правый', 'левый')): check(f'{t}: оригинал стёрт', c[y-90:y+90, x-50:x+50].min() > 235); check(f'{t}: перевод на месте', (res[y-60:y+60, x-70:x+70].min(2) < 90).sum() > 300)
print('дефектов:', bad); sys.exit(bad > 0)
