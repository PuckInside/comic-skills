"""Рисованные звуки близко к оригиналу и клин вокруг них: python tests/test_sounds.py
Стиль выбирается по буквам автора, рост, толщина и место - как были; обводка и хвосты стёрты; поле и рисунок вокруг целы;
лишние строки в бабле стёрты; регистр на странице, где букв мало."""
import os, sys
import numpy as np, cv2
sys.dont_write_bytecode = True
from test_places import run, bbox, write, W, K, ART, P, U
import typeset as T, inpaint as I

def ink(a, b, t=60): m = np.abs(a.astype(int)-b.astype(int)).max(2) > t; m[-60:] = False; return m      # внизу плашка «перевод ИИ»

def brush(im, c, h, col, seed=1):
    """БАМ кистью: каждый мазок сужается к концу и дрожит."""
    rg = np.random.default_rng(seed); w = .72*h; S = [[(0, 0), (0, 1)], [(0, 0), (.8, 0)], [(0, .5), (.8, .7), (0, 1)]], [[(0, 1), (.45, 0)], [(.45, 0), (.9, 1)], [(.2, .62), (.7, .62)]], [[(0, 1), (.1, 0)], [(.1, 0), (.5, .7)], [(.5, .7), (.9, 0)], [(.9, 0), (1, 1)]]
    a = np.zeros((*im.shape[:2],), np.uint8)
    for i, g in enumerate(S):
        for s in g:
            q = np.array(s, float)*[w, h]+[c[0]+(i-1.5)*1.35*w, c[1]-h/2]; n = 90; t = np.linspace(0, len(q)-1, n); x, y = (np.interp(t, range(len(q)), q[:, k]) for k in (0, 1)); r = h*.13*(1-.8*np.linspace(0, 1, n)**1.5)*(1+.35*np.interp(np.arange(n), np.arange(0, n, 6), rg.normal(size=len(range(0, n, 6)))))
            for u, v, z in zip(x, y, np.clip(r, 1, None)): cv2.circle(a, (int(u*16), int(v*16)), int(z*16), 255, -1, cv2.LINE_AA, 4)
    im[:] = (im*(1-a[..., None]/255.)+np.array(col)*(a[..., None]/255.)).astype(np.uint8); return bbox(a > 100)

def near(out, clean, b, tol=.2):
    """Перевод на месте оригинала: рамка надписи против рамки b."""
    x0, y0, x1, y1 = bbox(ink(out, clean)); h = b[3]-b[1]; w = b[2]-b[0]; r = (y1-y0)/h; return ([] if 1-tol < r < 1+tol else [f'рост {y1-y0}, в оригинале {h}'])+([] if x0 > b[0]-.12*w-6 and x1 < b[2]+.12*w+6 else [f'вышло за место: {x0}-{x1}, было {b[0]}-{b[2]}'])

def stroke(m): d = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5); r = d[(d == cv2.dilate(d, np.ones((3, 3), np.uint8))) & (d > 1)]; return 2*float(np.median(r))

def painted():
    im = np.full((400, 700, 3), 235, np.uint8); b = brush(im, (350, 200), 120, K); clean, out, log, _, _ = run(im, sfx=[dict(text='БАХ!', orig='BAM', area=(b[0]-12, b[1]-12, b[2]+12, b[3]+12), color='black', inpaint=False)])
    return ([] if 'мазками оригинала' in log else ['кисть автора не узнана'])+near(out, clean, b)+([] if clean.min() > 200 else ['остались следы оригинала'])

def marker(text='BOOM', new='БУМ!', cap=60):
    im = np.full((400, 700, 3), 235, np.uint8); write(im, text, (350, 200), cap, K, 560); m = im.max(2) < 120; b = bbox(m); clean, out, log, _, _ = run(im, sfx=[dict(text=new, orig=text, area=(b[0]-12, b[1]-12, b[2]+12, b[3]+12), color='black', inpaint=False)]); a, c = stroke(m), stroke(ink(out, clean, 110))
    return ([] if 'ровный фломастер' in log else ['фломастер не узнан'])+near(out, clean, b, .3)+([] if .7 < c/a < 1.35 else [f'толщина {c:.1f}, в оригинале {a:.1f}'])

def small():
    """Строчные буквы оригинала разного роста: перевод заглавными не скачет."""
    im = np.full((400, 700, 3), 235, np.uint8); write(im, 'Gulp', (350, 200), 40, K, 560); m = im.max(2) < 120; b = bbox(m); clean, out, _, _, _ = run(im, sfx=[dict(text='ГЛЫК', orig='Gulp', area=(b[0]-10, b[1]-10, b[2]+10, b[3]+10), color='black', inpaint=False)])
    _, _, s, _ = cv2.connectedComponentsWithStats(cv2.dilate(ink(out, clean, 110).astype(np.uint8), np.ones((3, 1), np.uint8))); h = s[1:, 3][s[1:, 4] > 60]; return ([] if h.max()/h.min() < 1.35 else [f'рост букв скачет: {sorted(int(v) for v in h)}'])+([] if h.max() > .6*(b[3]-b[1]) else [f'буквы мелкие: {h.max()}, в оригинале {b[3]-b[1]}'])

def outlined(bg, said=4, real=4, col='white', rot=None):
    """Белые буквы с обводкой на белом и на рисунке; обводка шире, чем указано."""
    im = np.full((420, 760, 3), 255, np.uint8)
    if bg == 'половина': im[210:] = ART
    if bg == 'рисунок': im[:] = ART
    a = np.zeros_like(im); write(a, 'BAM', (380, 210), 90, W, 700); a = a if rot is None else cv2.warpAffine(a, cv2.getRotationMatrix2D((380, 210), -rot, 1.), (760, 420)); im0 = im.copy(); im[cv2.dilate(a.max(2), U.EL(real)) > 100] = 12; t = a[..., :1]/255.; im = (im*(1-t)+255*t).astype(np.uint8); y, x = np.where((im != im0).any(2)); b = x.min(), y.min(), x.max(), y.max()
    clean, out, log, _, _ = run(im, sfx=[dict(text='БАМ', orig='BAM', area=(b[0]-6, b[1]-6, b[2]+6, b[3]+6), color=col, outline=[('black', said)], inpaint=False, **({} if rot is None else dict(rot=rot)))]); bad = near(out, clean, b, .3); left = (clean.max(2) < 40).sum()
    if os.environ.get('SAVE'): cv2.imwrite(f"{os.environ['SAVE']}/{bg}{real}{rot}.png", np.hstack([im, clean.astype(np.uint8), out.astype(np.uint8)])[..., ::-1])
    return bad+([] if left < 12 else [f'от обводки осталось {left} точек'])+([] if real < 1.5*said or 'обводка в оригинале' in log else ['нет заметки о ширине обводки'])

def hexa():
    im = np.full((300, 500, 3), 240, np.uint8); write(im, 'POP', (250, 150), 50, (138, 63, 63), 560); b = bbox(im[..., 1] < 150); clean, out, _, _, _ = run(im, sfx=[dict(text='ПУФ', orig='POP', area=(b[0]-8, b[1]-8, b[2]+8, b[3]+8), color='#8a3f3f', inpaint=False)]); return near(out, clean, b, .35)

def leftover():
    """В бабле три строки разного размера, найден один блок: остальные строки тоже стёрты. Обычный текст не раздут."""
    im = np.full((420, 700, 3), ART, np.uint8); cv2.ellipse(im, (350, 210), (190, 130), 0, 0, 360, W, -1, cv2.LINE_AA); write(im, 'NO!', (350, 130), 24, K, 800); write(im, 'I CANNOT DO IT\nTOO DANGEROUS', (350, 210), 13, K); write(im, 'SORRY!', (350, 288), 24, K, 800)
    clean, out, log, r, _ = run(im, text=[('*НЕТ!*/Я не могу, это/слишком опасно/*ПРОСТИТЕ!*', (350, 210))]); v = np.zeros((420, 700), np.uint8); cv2.ellipse(v, (350, 210), (180, 120), 0, 0, 360, 1, -1); print(log) if os.environ.get('SAVE') else 0; cv2.imwrite(os.environ['SAVE']+'/left.png', np.hstack([im, clean.astype(np.uint8), out.astype(np.uint8)])) if os.environ.get('SAVE') else 0; return ([] if clean[v > 0].min() > 200 else ['в бабле осталась строка оригинала'])+([] if r[0]['cap'] < 19 else [f"текст раздут: {r[0]['cap']:.0f}px вместо 13"])

def ribbon():
    """Фактурная плашка рядом с белым полем, точка на букве: находится плашка, а не поле."""
    im = np.full((400, 700, 3), 255, np.uint8); im[190:380, 30:670] = (150, 190, 200); q = im[178:222, 60:260]; q[:] = np.clip(np.array((165, 135, 98))+cv2.GaussianBlur(np.random.default_rng(3).normal(size=(44, 200, 1)), (0, 0), 3).reshape(44, 200, 1)*60, 0, 255); write(im, 'The next day', (160, 200), 14, K); r = []
    for x in range(120, 205, 12):
        B = P.balloon(im, (x, 200)); r += [] if B.bg.mean() < 200 and B.ink.sum() > 300 else [x]
    return [] if len(r) < 2 else [f'плашка не найдена из точек {r}']

def sparse():
    """Букв на странице мало: строчные узнаются по двум высотам, заглавные разного размера - нет."""
    f = lambda *h: dict(n=len(h), hs=np.array(h, float)); a = P.two_heights([f(15, 15, 14.5, 10.2, 10.2, 15.5, 15.2, 10.2), f(14.5, 10.2, 10.5, 14, 9.8, 14), f(13.5, 10.2, 14.5, 10.2, 10.2, 10, 14, 14, 10, 10, 13.8)]); b = P.two_heights([f(*[14, 14.3, 13.8, 14.1]*3), f(*[20, 20.2, 19.8, 20.1]*2), f(14, 14.2, 13.9, 14, 14.1, 14)])
    return ([] if a and abs(a[0]-10.2) < .5 and abs(a[1]-14.3) < .8 else [f'строчные не узнаны: {a}'])+([] if b is None else [f'заглавные приняты за строчные: {b}'])

def patch():
    """Край страницы продолжается под стёртым, но фактурный рисунок рядом ровным пятном не закрашивается."""
    rg = np.random.default_rng(4); im = np.full((600, 600, 3), 255, np.uint8); im[:, :500] = np.clip(np.array((140, 90, 65))+np.linspace(0, -28, 600)[:, None, None]+cv2.GaussianBlur(rg.normal(size=(600, 500)), (0, 0), 2)[..., None]*22, 0, 255); g = np.zeros((600, 600), bool); g[200:360, 380:560] = True; bad = im.copy(); bad[g] = (1, 200, 3); out = bad.copy(); I.straight(np.where(g[..., None], 12, im).astype(np.uint8), out, g)
    far = (out[200:360, 380:480] != bad[200:360, 380:480]).any(2).mean(); return [] if far < .05 else [f'рисунок закрашен на {far:.0%}']

CASES = {'кисть автора': painted, 'фломастер': marker, 'фломастер, слово длиннее': lambda: marker('BOOM', 'БАБАХ!'), 'строчный оригинал': small, 'обводка, белый фон': lambda: outlined('белый'), 'обводка на границе кадра': lambda: outlined('половина'), 'обводка на рисунке': lambda: outlined('рисунок'),
         'обводка шире указанной': lambda: outlined('рисунок', 4, 9), 'слово повёрнуто целиком': lambda: outlined('рисунок', rot=-66), 'цвет записью #rrggbb': hexa, 'лишние строки в бабле': leftover, 'фактурная плашка': ribbon, 'мало букв, регистр': sparse, 'край страницы без пятна': patch}

def one(k):
    try: return k, CASES[k]()
    except Exception as e: return k, [f'{type(e).__name__}: {e}']

if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(min(4, os.cpu_count())) as ex: R = list(ex.map(one, sys.argv[1:] or CASES))
    for k, bad in R: print(f"{'БРАК' if bad else 'ок  '} {k}"+(': '+'; '.join(bad) if bad else ''))
    n = sum(bool(b) for _, b in R); print(f'брак: {n}'); sys.exit(n > 0)
