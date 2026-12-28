"""Звуки и стирание на рисованных страницах: python tests/test_sounds.py [случай ...]
Буквы встают между линиями, рисунок вокруг цел, баблы и keep сверху, белое поле и рамки не портятся."""
import math
from helpers import *

YEL, OL = (250, 210, 30), (66, 56, 14)
yellow = lambda a: (a[..., 0]-a[..., 2] > 110) & (a[..., 1] > 130)
def snd(**k): return dict(dict(text='Писк', top=[(120, 170), (300, 150), (480, 175)], bottom=[(120, 250), (300, 232), (480, 255)], color=YEL, outline=[(OL, 3)]), **k)
def noisy(h=420, w=600): return np.random.default_rng(1).integers(70, 110, (h, w, 1)).astype(np.uint8).repeat(3, 2)
def squit(im, c=(300, 208), cap=70):
    a = np.zeros_like(im); write(a, 'SQUIT', c, cap, W, 700, R=230); im[cv2.dilate(a.max(2), U.EL(3)) > 100] = OL; im[a.max(2) > 100] = YEL; return a.max(2) > 100

def between():
    """Новое слово стоит ровно между линиями и на всю их длину, старое стёрто."""
    im = noisy(); squit(im); clean, out, *_ = run(im, sfx=[snd()]); y, x = np.where(yellow(out)); bad = [] if yellow(clean).sum() < 30 else [f'след оригинала: {yellow(clean).sum()} точек']
    if not len(y): return bad+['звука нет']
    if x.min() > 150 or x.max() < 450 or x.min() < 110 or x.max() > 490: bad.append(f'по ширине {x.min()}..{x.max()} вместо 120..480')
    for u, v in ((140, 190), (270, 330), (410, 465)):
        q = y[(x > u) & (x < v)]; c = (u+v)/2; t, b = np.interp(c, (120, 300, 480), (170, 150, 175)), np.interp(c, (120, 300, 480), (250, 232, 255))
        if len(q) and (q.min() < t-9 or q.max() > b+9): bad.append(f'у x={c:.0f} буквы {q.min()}..{q.max()}, линии {t:.0f}..{b:.0f}')
    return bad

def hatch():
    """Тёмная штриховка цвета обводки вокруг букв - рисунок: она не стирается."""
    im = np.full((420, 600, 3), (150, 60, 50), np.uint8)
    for x in range(-400, 600, 12): cv2.line(im, (x, 0), (x+400, 419), (62, 40, 22), 3, cv2.LINE_AA)
    src = im.copy(); ink = squit(im); clean, *_ = run(im, sfx=[snd()]); far = ~(cv2.dilate(ink.astype(np.uint8), U.EL(14)) > 0); d = (np.abs(clean-src.astype(int)).max(2) > 25) & far; k = d.sum()/max(1, far[120:300, 80:520].sum())
    return ([] if k < .01 else [f'стёрта штриховка вокруг: {k:.1%}'])+([] if yellow(clean).sum() < 30 else ['след оригинала'])

def front():
    """Бабл поверх звука остаётся сверху целым."""
    im = noisy(); squit(im); oval(im, (300, 215), (90, 42), 0); write(im, 'HELLO', (300, 215), 13, K); _, out, *_ = run(im, text=[('Привет', (300, 240))], sfx=[snd()]); z = np.zeros(im.shape[:2], np.uint8); cv2.ellipse(z, (300, 215), (86, 38), 0, 0, 360, 1, -1); y = yellow(out)
    return ([] if not y[z > 0].any() else [f'звук зашёл на бабл: {y[z > 0].sum()} точек'])+([] if y[z == 0].sum() > 2000 else ['звука нет'])

def keep():
    """Рисунок цвета букв под keep не стёрт и лежит поверх нового звука."""
    im = noisy(); squit(im); cv2.circle(im, (300, 200), 30, (235, 200, 40), -1); cv2.circle(im, (300, 200), 8, (200, 0, 0), -1); ring = [(300+29*math.cos(t), 200+29*math.sin(t)) for t in np.linspace(0, 6.28, 24)]
    clean, out, *_ = run(im, sfx=[snd()], keep=[ring]); z = np.zeros(im.shape[:2], np.uint8); cv2.circle(z, (300, 200), 25, 1, -1); src = P.E.denoise(im).astype(int); d = max(np.abs(a-src).max(2)[z > 0].max() for a in (clean, out)); return [] if d < 12 else [f'рисунок изменён на {d}']

def paint():
    """Под буквами белое поле: участок закрашен ровно, без следов."""
    im = noisy(); im[100:300] = 255; squit(im); clean, *_ = run(im, sfx=[snd()], paint=[((0, 100, 600, 300), 'white')]); return [] if clean[104:296].min() > 250 else [f'на поле остался цвет {clean[104:296].min()}']

def second():
    """Сеть оставила кусок старой буквы: второй проход его убирает и не портит остальное."""
    import helpers; im = noisy(); squit(im); calls = []; keep_ = helpers.plainfill
    def lazy(a, m, pad=160):
        calls.append(m.dtype); r = keep_(a, m)
        if len(calls) == 1: q = m.copy(); q[:, :290] = q[:, 312:] = False; r[q] = YEL
        return r
    helpers.plainfill = lazy
    try: clean, *_ = run(im, sfx=[snd()])
    finally: helpers.plainfill = keep_
    return ([] if len(calls) > 1 else ['второго прохода не было'])+([] if all(t == bool for t in calls) else ['маска не логическая'])+([] if yellow(clean).sum() < 30 else ['след остался'])

def layers():
    """Порядок списка - порядок слоёв."""
    im = noisy(); squit(im); _, out, *_ = run(im, sfx=[snd(outline=[]), snd(text='Бах', color=(200, 20, 20), outline=[], top=[(230, 150), (380, 150)], bottom=[(230, 250), (380, 250)])]); red = (out[..., 0]-out[..., 1] > 120) & (out[..., 1] < 70); return [] if red.sum() > 2500 else [f'верхнего слоя видно {red.sum()} точек']

def edge():
    """Слово уходит за край страницы: линия с отрицательным x, видна только его часть."""
    im = noisy(); write(im, 'QUIT', (60, 210), 70, YEL, 700, R=230); clean, out, *_ = run(im, sfx=[snd(top=[(-150, 172), (190, 172)], bottom=[(-150, 250), (190, 250)], outline=[])]); y, x = np.where(yellow(out)); return ([] if len(x) and x.min() == 0 and x.max() < 200 else ['слово не у края'])+([] if yellow(clean).sum() < 30 else ['след оригинала'])

def sign():
    """Надпись на предмете: ровная строка по центру места."""
    im = np.full((420, 600, 3), 200, np.uint8); write(im, 'OPEN NOW', (300, 210), 26, K, 500); clean, out, *_ = run(im, sfx=[dict(text='Открыто', sign=True, color='black', font='hand:500', top=[(210, 197), (390, 197)], bottom=[(210, 223), (390, 223)])]); y, x = np.where(out[60:360].max(2) < 90); return ([] if clean[60:360].min() > 170 else ['след оригинала'])+([] if len(x) and abs((x.min()+x.max())/2-300) < 12 and np.ptp(y) < 40 else ['строка не на месте'])

def warn():
    """Линии не там: скрипт сообщает, а не молчит."""
    im = noisy(); squit(im); return [] if 'ЗВУК МИМО' in run(im, sfx=[snd(top=[(120, 320), (480, 320)], bottom=[(120, 390), (480, 390)])])[2] else ['нет предупреждения']

def even():
    """Ровный фон вокруг пятна - ровная заливка; рисунок хотя бы с одного края - всё пятно нейросети."""
    a = np.full((300, 600, 3), 9, np.uint8); a[:, 400:] = np.random.default_rng(1).integers(0, 255, (300, 200, 1)); g = np.zeros((300, 600), bool); g[40:200, 40:300] = True; g[230:260, 40:500] = True
    b, e = N.plain(a, g); return ([] if e[40:200, 40:300].all() and abs(b[40:200, 40:300].astype(int)-9).max() < 3 else ['ровный фон не узнан'])+(['рисунок принят за ровный фон'] if e[230:260].any() else [])

def border():
    """Звук перекрыл белое поле между кадрами: рамки и поле продолжаются прямо, штриховка рядом - нет."""
    im = np.full((700, 700, 3), 150, np.uint8); rg = np.random.default_rng(2)
    for x in range(0, 700, 9): cv2.line(im, (x, int(rg.integers(0, 80))), (x+30, 699), (60,)*3, 2, cv2.LINE_AA)
    a, b = np.array([250, -20]), np.array([420, 720]); u = (b-a)/np.hypot(*(b-a)); k = np.array([-u[1], u[0]]); cv2.fillPoly(im, [np.int32([a+k*22, b+k*22, b-k*22, a-k*22])], W, cv2.LINE_AA)
    for s in (-22, 22): cv2.line(im, tuple(np.int32(a+k*s)), tuple(np.int32(b+k*s)), K, 5, cv2.LINE_AA)
    g = np.zeros((700, 700), bool); g[230:470, 180:500] = True; bad = im.copy(); bad[g] = 150; out = bad.copy(); N.straight(bad, out, g); p = lambda s, t: out[tuple((a+k*s+u*t).round().astype(int)[::-1])].astype(int); R = range(290, 480, 10)
    r = ([] if all(p(0, t).min() > 235 for t in R) else ['поле не белое'])+([] if all(p(s, t).max() < 70 for t in R for s in (-22, 22)) else ['рамка прервана']); d = (out != bad).any(2); far = np.abs((np.stack(np.meshgrid(np.arange(700), np.arange(700)), -1)-a)@k) > 40; return r+([] if not (d & far).any() else ['продолжена штриховка'])

def bang():
    """В тесном месте «!» не слипается с буквой: просвет между обводками остаётся."""
    import sfx
    T.LANG = 'ru'; A = sfx.draw((260, 320), 'БАМ!', [(75, 85), (255, 55)], [(52, 168), (230, 150)], 1, 'russo-one', .35, .01, line=4)[0]; t = np.linspace(0, 1, 60); best = 0
    for u in np.arange(.7, .98, .004): a, b = sfx.along([(75, 85), (255, 55)], u), sfx.along([(52, 168), (230, 150)], u); q = a+(b-a)*t[:, None]; best += cv2.remap(A, np.float32(q[:, :1]), np.float32(q[:, 1:]), cv2.INTER_LINEAR).max() < .25
    return [] if best >= 2 else ['«!» слиплось с буквой']

def cases(): return {'восклицательный знак': bang, 'между линиями': between, 'штриховка цела': hatch, 'бабл поверх звука': front, 'keep': keep, 'белое поле': paint, 'второй проход': second, 'слои': layers, 'за краем страницы': edge, 'надпись на предмете': sign, 'линии мимо': warn, 'ровный фон': even, 'рамка под звуком': border}

if __name__ == '__main__': main(cases)
