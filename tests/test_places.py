"""Место надписи в трудных случаях: python tests/test_places.py
Бабл, слитый с белым полем; две реплики в одном бабле; длинный звук; крик на странице; надпись в одну строку на ленте;
звук на поле рядом с таким баблом; регистр и жирность в коротких репликах; точка мимо бабла;
текст с обводкой прямо на рисунке; записи outline; одно слово набором."""
import os, re, sys, io, contextlib, tempfile
import numpy as np, cv2
sys.dont_write_bytecode = True
sys.path.insert(0, os.environ.get('SCRIPTS') or os.path.join(os.path.dirname(os.path.abspath(__file__)), '../plugins/comic-typeset/skills/comic-typeset/scripts'))
from PIL import Image
import page as P, bubble as U
from test_style import write

W, K, ART = (255,)*3, (10,)*3, (90, 70, 60)

def run(im, **k):
    """-> клин, готовая страница, вывод, уложенные реплики, страница"""
    d = tempfile.mkdtemp(); Image.fromarray(im).save(f'{d}/p.png'); got = {}; fp = U.fit_page; U.fit_page = lambda *a, **q: got.setdefault('r', fp(*a, **q))
    try:
        with contextlib.redirect_stdout(io.StringIO()) as log: pg, _ = P.run(f'{d}/p.png', out=f'{d}/o', noise=None, sheet=False, label=False, why='тест', **{'lang': 'ru', **k})
    finally: U.fit_page = fp
    a = lambda n: np.array(Image.open(f'{d}/o_{n}.png').convert('RGB')).astype(int); return a('clean'), a(k.get('lang', 'ru')), log.getvalue(), (got['r'][0] if 'r' in got else None), pg

def bbox(m): y, x = np.where(m); return x.min(), y.min(), x.max(), y.max()

def gutter(side):
    """Панель без рамки, бабл открыт в белое поле: середина видимой части, а не овала, дорисованного на поле."""
    im = np.full((700, 900, 3), 255, np.uint8); im[60:640, 60:840] = ART; a, b = (120, 70) if side == 'top' else (96, 57); c = dict(top=(400, 90), right=(802, 330), left=(98, 330))[side]; cv2.ellipse(im, c, (a, b), 0, 0, 360, W, -1, cv2.LINE_AA)
    v = np.zeros((700, 900), np.uint8); cv2.ellipse(v, c, (a, b), 0, 0, 360, 1, -1); y, x = np.where(v[60:640, 60:840]); want = np.array([x.mean()+60, y.mean()+60]); write(im, 'HELLO\nTHERE', want, 13, K); _, _, _, r, _ = run(im, text=[('Привет вам!', tuple(want+[0, 24]))])
    d = np.array([r[0]['x'], r[0]['y']])-want; k = 0 if side != 'top' else 1; return [] if abs(d[k]) < 7 and abs(d[1-k]) < 7 else [f'сдвиг {d[0]:+.0f},{d[1]:+.0f}px']

def framed():
    """Рамка чёрная, бабл за ней спрятан: по-прежнему центр целого овала."""
    im = np.full((700, 900, 3), 255, np.uint8); im[60:640, 60:840] = ART; cv2.ellipse(im, (400, 110), (150, 90), 0, 0, 360, W, -1, cv2.LINE_AA); cv2.ellipse(im, (400, 110), (150, 90), 0, 0, 360, K, 3, cv2.LINE_AA); im[:60] = 255; cv2.rectangle(im, (60, 60), (840, 640), K, 5)
    write(im, 'HELLO\nTHERE', (400, 135), 13, K); _, _, _, r, _ = run(im, text=[('Привет вам!', (400, 165))]); d = r[0]['y']-110; return [] if abs(d) < 9 else [f'сдвиг {d:+.0f}px']

def pair():
    im = np.full((600, 700, 3), ART, np.uint8); cv2.ellipse(im, (350, 300), (170, 190), 0, 0, 360, W, -1, cv2.LINE_AA); cv2.ellipse(im, (350, 300), (170, 190), 0, 0, 360, K, 3, cv2.LINE_AA); A, B = (410, 220), (285, 350); write(im, 'ЧТО ЖЕ\nЭТО', A, 13, K); write(im, 'ГОРА\nУПАЛА', B, 13, K)
    _, _, _, r, _ = run(im, text=[('Что же это', (410, 220)), ('Гора упала', (285, 350))]); d = [np.hypot(q['x']-c[0], q['y']-c[1]) for q, c in zip(r, (A, B))]; return [] if max(d) < 22 else [f'реплики съехали на {d[0]:.0f} и {d[1]:.0f}px']

def tall():
    """Одна буква выше остальных на всю страницу - ещё не строчные; раньше страница падала."""
    im = np.full((400, 1100, 3), ART, np.uint8); T = [('МИСС\nНАИИ', 170), ('МИССИС', 430), ('НИНАМ', 690), ('СИНИМ', 950)]
    for t, x in T: cv2.ellipse(im, (x, 200), (110, 70), 0, 0, 360, W, -1, cv2.LINE_AA); write(im, t, (x, 200), 14, K)
    write(im, 'Н', (222, 209), 17, K); _, _, log, _, _ = run(im, text=[(t.replace('\n', ' '), (x, 235)) for t, x in T]); return [] if 'заглавные' in log else ['заглавные приняты за строчные']

def longer():
    im = np.full((400, 900, 3), 235, np.uint8); write(im, 'DAT', (450, 200), 60, K, 700); clean, out, log, _, _ = run(im, sfx=[dict(text='СВИДАНИЕ?!', orig='', style='hand', dry=-1, area=(360, 150, 540, 250), color='black')]); m = (out < 110).all(2); n = cv2.connectedComponentsWithStats(m.astype(np.uint8))[2][1:]; x = n[n[:, 4] > 25]
    return ([] if len(x) >= 11 else [f'частей букв {len(x)}: слово обрезано'])+([] if 'ШИРЕ ОРИГИНАЛА' in log else ['нет предупреждения'])

def shout():
    im = np.full((600, 900, 3), ART, np.uint8); T = [('ПРИВЕТ\nТЕБЕ', (150, 130), 13), ('И ТЕБЕ\nТОЖЕ', (450, 130), 13), ('ПОШЛИ\nДОМОЙ', (750, 130), 13)]
    for t, c, h in T: cv2.ellipse(im, c, (62, 46), 0, 0, 360, W, -1, cv2.LINE_AA); write(im, t, c, h, K)
    cv2.ellipse(im, (450, 430), (110, 60), 0, 0, 360, W, -1, cv2.LINE_AA); write(im, 'ЧТО?!', (450, 430), 40, K, 700)
    text = [('Приветствую/тебя', (150, 130)), ('И тебе/тоже', (450, 130)), ('Пошли/домой', (750, 130))]; tail = [('Свида-/ние?!', (450, 385), dict(cap=44))]; a = run(im, text=text)[3]; b = run(im, text=text+tail)[3]; d = b[0]['cap']/a[0]['cap']; return [] if d > .97 else [f'остальные реплики уменьшились до {d:.0%}']

def ribbon(rot):
    im = np.full((420, 600, 3), ART, np.uint8); c = (300, 210); cv2.fillPoly(im, [np.int32(cv2.boxPoints((c, (330, 60), -rot)))], (252, 252, 252)); src = 'Мы будем скучать'; write(im, src, c, 17, K, 440, rot); area = [tuple(p) for p in cv2.boxPoints((c, (290, 46), -rot))]
    clean, out, log, _, _ = run(im, sfx=[dict(text='Нам вас не хватает', area=area, color='black', font='hand:440')]); f = lambda a: cv2.warpAffine((np.clip(255-a.max(2), 0, 255) > 120).astype(np.uint8)*255, cv2.getRotationMatrix2D(c, -rot, 1.), (600, 420))[180:240, 150:450] > 120
    if not f(out).any(): return ['текста нет']
    x0, y0, x1, y1 = bbox(f(out)); u0, v0, u1, v1 = bbox(f(im.astype(int))); bad = [] if abs((x0+x1-u0-u1)/2) < 14 and y1-y0 < 1.45*(v1-v0) else [f'строка {x1-x0}x{y1-y0}, в оригинале {u1-u0}x{v1-v0}']; m = cv2.fillPoly(np.zeros((420, 600), np.uint8), [np.int32(cv2.boxPoints((c, (310, 48), -rot)))], 1) > 0
    return bad+([] if clean[m].min() > 215 else ['остались следы оригинала'])

def margin():
    """Бабл слит с белым полем, звук вылезает на то же поле: поле не бабл, звук на нём целый."""
    im = np.full((700, 900, 3), 255, np.uint8); im[60:640, 60:840] = ART; cv2.ellipse(im, (300, 85), (120, 70), 0, 0, 360, W, -1, cv2.LINE_AA); write(im, 'HELLO', (300, 105), 13, K); write(im, 'CLACK', (765, 400), 60, (230, 20, 90), 700)
    k = dict(sfx=[dict(text='КЛАЦ', orig='', style='hand', dry=-1, area=(620, 340, 899, 460), color=(230, 20, 90), inpaint=False)]); clean, out, _, _, _ = run(im, text=[('Привет', (300, 130))], **k); _, alone, _, _, _ = run(im, **k); pink = lambda a: (a[..., 0]-a[..., 1] > 60) & (np.arange(900) > 842)
    d = int((pink(out) ^ pink(alone)).sum()); return ([] if not pink(clean).any() else [f'на поле остался след оригинала ({int(pink(clean).sum())} точек)'])+([] if d < .03*pink(alone).sum() else [f'звук на поле выеден: {d} точек из {int(pink(alone).sum())}'])

def bold():
    """Обычных реплик мало, есть размеченные: толщина обычного меряется без них, целиком жирная реплика остаётся жирной."""
    im = np.full((420, 900, 3), ART, np.uint8); T = [('ОБЫЧНЫЙ\nТЕКСТ ТУТ', 440, 'Обычный текст тут'), ('СОВСЕМ\nДРУГОЕ', 800, 'Совсем другое'), ('ПРОСТО\nНЕЛЬЗЯ', 800, '*Просто* нельзя'), ('БЕГИ ЖЕ\nСКОРЕЕ', 800, '*Беги* же скорее')]
    for i, (t, w, _) in enumerate(T): c = 130+213*i; cv2.circle(im, (c, 200), 95, W, -1, cv2.LINE_AA); write(im, t, (c, 200), 14, K, w)
    _, _, log, _, pg = run(im, text=[(t, (130+213*i, 200)) for i, (_, _, t) in enumerate(T)]); t = pg.I[1][0]; return [] if t[0] in '#*' else ['жирная реплика стала обычной']

def low():
    """Короткие реплики, где высоких букв больше, чем низких: всё равно строчные. Высоты сняты с настоящей страницы."""
    A = [dict(n=6, hs=[12.8, 12.8, 11.5, 9., 9.2, 12.5], body=[12.8, 12.8, 11.5, 9.], first=1.06), dict(n=6, hs=[13., 12.8, 12.8, 8.8, 13., 8.5], body=[13., 12.8, 12.8, 8.5], first=1.), dict(n=9, hs=[13.2, 10., 12.8, 12.8, 13., 12.8, 8.8, 8.8, 12.8], body=[13.2, 12.8, 12.8, 13., 12.8, 8.8, 8.8], first=1.)]
    r = P.small_letters([{k: np.array(v) if isinstance(v, list) else v for k, v in m.items()} for m in A]); return [] if r and abs(r-12.8) < .5 else [f'высота заглавной {r} вместо 12.8']

def miss():
    im = np.full((420, 700, 3), 255, np.uint8); cv2.ellipse(im, (200, 200), (120, 70), 0, 0, 360, K, 3); write(im, 'HELLO\nTHERE', (200, 200), 13, K); cv2.circle(im, (500, 200), 3, K, -1); _, _, log, _, _ = run(im, text=[('Совсем не туда попали', (500, 215))]); return [] if 'ТОЧКА МИМО' in log or 'букв в этом месте не нашлось' in log else ['нет предупреждения']

def halo(bg):
    """Чёрные буквы с белой обводкой прямо на рисунке: фон того же цвета, что и буквы. Находятся буквы, а не фон."""
    im = np.full((420, 700, 3), 6, np.uint8)
    if bg == 'растр': im[::4, ::4] = im[2::4, 2::4] = 150
    if bg == 'серый': im[:] = 120
    c = (350, 210); a = np.full((420, 700, 3), 0, np.uint8); write(a, 'ТЫ НЕ\nПОВЕРИШЬ', c, 18, W); im[cv2.dilate(a.max(2), U.EL(5)) > 100] = 255; write(im, 'ТЫ НЕ\nПОВЕРИШЬ', c, 18, K); src = im.astype(int); q = np.s_[160:262, 250:450]
    clean, out, log, _, _ = run(im, sfx=[dict(text='КАК ЖЕ/Я РАД', area=(262, 168, 438, 252), color='black', outline=[('white', 3)], inpaint=False)]); m = re.search(r'буквы ([\d, ]+) px', log)
    if not m: return ['букв не нашлось: '+log.strip()[-120:]]
    h = [int(v) for v in m[1].split(',')]; lt = lambda z: (z[q].min(2) > 215); body = cv2.morphologyEx(lt(out).astype(np.uint8), cv2.MORPH_CLOSE, U.EL(6)) > 0; dark = ((out[q].max(2) < 60) & body).sum()
    return ([] if len(h) == 2 and all(15 <= v <= 21 for v in h) else [f'высота букв {h}, в оригинале 18'])+([] if .25*lt(src).sum() < lt(out).sum() else [f'обводки почти нет: {lt(out).sum()} точек, в оригинале {lt(src).sum()}'])+([] if dark > 400 else ['буквы не видны'])+([] if lt(clean).sum() < 30 else [f'следы обводки: {lt(clean).sum()} точек'])

def edge():
    """Звук с обводкой обрезан краем страницы и слипся с соседним: это буквы, а не фон."""
    im = np.full((300, 500, 3), (150, 60, 60), np.uint8); a = np.zeros((300, 500, 3), np.uint8); cv2.putText(a, 'SQUIT', (-22, 170), cv2.FONT_HERSHEY_DUPLEX, 3, W, 14, cv2.LINE_AA); cv2.line(a, (250, 150), (420, 130), W, 12, cv2.LINE_AA); cv2.line(a, (420, 130), (420, 299), W, 12, cv2.LINE_AA)
    im[cv2.dilate(a.max(2), U.EL(4)) > 100] = 20; im[a.max(2) > 100] = (245, 210, 30); area = (0, 90, 330, 190); m = P.sfx_mask(im, area, (245, 210, 30)); n = P.lit(im, m, (245, 210, 30), area); return [] if n.sum() > .97*m.sum() else [f'осталось {n.sum()/m.sum():.0%} букв']

def rings():
    """outline у реплики: имя цвета и число, список колец, цвет числами - одно и то же. Два кольца - видны оба."""
    im = np.full((300, 400, 3), 235, np.uint8); cv2.ellipse(im, (200, 150), (150, 90), 0, 0, 360, W, -1, cv2.LINE_AA); cv2.ellipse(im, (200, 150), (150, 90), 0, 0, 360, K, 3, cv2.LINE_AA); write(im, 'HELLO\nTHERE', (200, 150), 16, K); R = []; bad = []
    for o in ([('red', 4)], ('red', 4), ((255, 0, 0), 4), [((255, 0, 0), 4)]):
        try: R.append(run(im, text=[('Привет вам', (200, 180), dict(outline=o))])[1])
        except Exception as e: bad.append(f'{o}: {type(e).__name__} {str(e)[:60]}')
    red = lambda a: ((a[..., 0] > 200) & (a[..., 1] < 60)).sum()
    if not bad and (red(R[0]) < 200 or any((r != R[0]).any() for r in R)): bad.append('записи дают разное')
    if not bad: a = run(im, text=[('Привет вам', (200, 180), dict(outline=[((0, 0, 255), 7), ('red', 3)]))])[1]; bad += [] if red(a) > 200 and ((a[..., 2] > 200) & (a[..., 0] < 60)).sum() > 200 else ['второго кольца не видно']
    try: run(im, text=[('Привет вам', (200, 180), dict(outline='white'))]); bad.append('ошибка в записи не замечена')
    except ValueError as e: bad += [] if 'outline' in str(e) else [f'непонятная ошибка: {e}']
    return bad

def italic():
    """Буквы оригинала наклонены: скрипт подсказывает slant, с ним наклон тот же."""
    a = np.zeros((420, 700, 3), np.uint8); write(a, 'НИНА ПИЛИ\nИНЕЙ НЕ ПИЛ', (350, 210), 24, W); a = cv2.warpAffine(a, np.float32([[1, -.22, .22*210], [0, 1, 0]]), (700, 420)); im = np.full((420, 700, 3), 90, np.uint8); im = np.maximum(im, a); it = dict(text='ПЕЙ НИНА/ИЛИ НЕ ПЕЙ', area=(190, 150, 510, 270), color='white')
    _, _, log, _, _ = run(im, sfx=[it]); _, out, _, _, _ = run(im, sfx=[dict(it, slant=.22)]); t = P._tilt(P._tilt_curve(cv2.resize(((out[140:280, 180:520].min(2)-90)/165).astype(np.float32), None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC))); return ([] if 'slant=' in log else ['нет подсказки'])+([] if .12 < t < .32 else [f'наклон {t:.2f} вместо 0.22'])

def even():
    """Ровный фон вокруг всего пятна - ровная заливка. Рисунок хотя бы с одного края - всё пятно нейросети: полузаливка даёт ступеньки."""
    import inpaint as I
    a = np.full((300, 600, 3), 9, np.uint8); a[:, 400:] = np.random.default_rng(1).integers(0, 255, (300, 200, 1)); g = np.zeros((300, 600), bool); g[40:200, 40:300] = True; g[230:260, 40:500] = True
    b, e = I.plain(a, g); return ([] if e[40:200, 40:300].all() and abs(b[40:200, 40:300].astype(int)-9).max() < 3 else ['ровный фон не узнан'])+(['рисунок принят за ровный фон'] if e[230:260].any() else [])

def border():
    """Звук перекрыл белое поле между кадрами: рамки и поле продолжаются прямо, штриховка рядом - нет."""
    import inpaint as I, math
    im = np.full((700, 700, 3), 150, np.uint8); rg = np.random.default_rng(2)
    for x in range(0, 700, 9): cv2.line(im, (x, int(rg.integers(0, 80))), (x+30, 699), (60,)*3, 2, cv2.LINE_AA)
    a, b = np.array([250, -20]), np.array([420, 720]); u = (b-a)/np.hypot(*(b-a)); k = np.array([-u[1], u[0]]); cv2.fillPoly(im, [np.int32([a+k*22, b+k*22, b-k*22, a-k*22])], W, cv2.LINE_AA)
    for s in (-22, 22): cv2.line(im, tuple(np.int32(a+k*s)), tuple(np.int32(b+k*s)), K, 5, cv2.LINE_AA)
    g = np.zeros((700, 700), bool); g[230:470, 180:500] = True; bad = im.copy(); bad[g] = 150; out = bad.copy(); n = I.straight(bad, out, g); p = lambda s, t: out[tuple((a+k*s+u*t).round().astype(int)[::-1])].astype(int); T = range(290, 480, 10)
    r = ([] if all(p(0, t).min() > 235 for t in T) else ['поле не белое'])+([] if all(p(s, t).max() < 70 for t in T for s in (-22, 22)) else ['рамка прервана']); d = (out != bad).any(2); far = np.abs((np.stack(np.meshgrid(np.arange(700), np.arange(700)), -1)-a)@k) > 40; return r+([] if not (d & far).any() else ['продолжена штриховка'])

def word():
    """Одно слово поверх рисунка набором, а не рисованным звуком: style='sign'."""
    im = np.full((300, 500, 3), 120, np.uint8); write(im, 'ЁСИКИ', (250, 150), 20, W); _, _, log, _, _ = run(im, sfx=[dict(text='ДАВАЙ', style='sign', area=(180, 125, 320, 175), color='white')]); return [] if 'надпись «ДАВАЙ»' in log else ['слово нарисовано как звук']

CASES = {'поле сверху': lambda: gutter('top'), 'поле справа': lambda: gutter('right'), 'поле слева': lambda: gutter('left'), 'чёрная рамка: целый овал': framed, 'две реплики в бабле': pair, 'одна высокая буква': tall, 'длинный звук': longer, 'крик не уменьшает страницу': shout,
         'лента прямо': lambda: ribbon(0), 'лента под углом 60': lambda: ribbon(60), 'звук на белом поле': margin, 'жирная реплика': bold, 'строчные в коротких репликах': low, 'точка мимо бабла': miss,
         'текст с обводкой на чёрном': lambda: halo('чёрный'), 'текст с обводкой на растре': lambda: halo('растр'), 'текст с обводкой на сером': lambda: halo('серый'), 'звук с обводкой у края страницы': edge, 'записи обводки': rings, 'наклонные буквы': italic, 'ровный фон': even, 'рамка под звуком': border, 'одно слово набором': word}

def one(k):
    try: return k, CASES[k]()
    except Exception as e: return k, [f'{type(e).__name__}: {e}']

if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(min(4, os.cpu_count())) as ex: R = list(ex.map(one, sys.argv[1:] or CASES))
    for k, bad in R: print(f"{'БРАК' if bad else 'ок  '} {k}"+(': '+'; '.join(bad) if bad else ''))
    n = sum(bool(b) for _, b in R); print(f'брак: {n}'); sys.exit(n > 0)
