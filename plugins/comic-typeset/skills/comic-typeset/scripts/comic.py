"""Режим комикса: цветная страница с баблами, текст горизонтально. Только для комиксов: мангу и вебтун не берёт.

Клин, поиск баблов и рисование общие с page.py, своё - раскладка строк и приёмка. Как работать - references/comic.md.

    from comic import comic
    comic('01.jpg', out='01', lang='ru', text=[('Прикольные?!', (146,930)), (['Длинно', 'Коротко'], (388,735))])

Размер букв как в оригинале, один на всю страницу; исключение - только с причиной (why='крик'). Реплике тесно - перенос по слогам и вариант короче: это нормальная работа.
Мельче буквы (shrink) и больше бабл (redraw) - жульничество, только крайний случай: без перебора вариантов режим до них не пускает и каждый раз говорит о них вслух.
Приёмка по готовым пикселям: не прошла - файл называется *_ЧЕРНОВИК.png, comic() возвращает ok=False.
"""
import contextlib, itertools, math, os, re, unicodedata
import numpy as np, cv2

import core as T, layout as Y, lettering as X, page as P

# Пороги сняты с оригинала и с ручного тайпа одной и той же страницы. Длины - в высотах заглавной буквы.
AIR = 1.5          # столько воздуха до края хочется
AIR_MIN = 1.0      # меньше - брак, если только в оригинале этого бабла не было так же тесно
TRY_SHRINK, TRY_REDRAW = 3, 5     # сколько вариантов текста перепробовать до крайних мер
SHRINK = .8        # ниже этого кегль не опускать даже в крайнем случае
GROW = 1.35        # больше, чем во столько раз, бабл не растягивать
SIZE_MIN = .93     # высота строчных букв относительно оригинала
OFF_MAX = .5       # сдвиг блока от середины бабла
TALL, GREY = 2.5, 14        # выше, чем во столько раз, - вебтун; бледнее - чёрно-белая страница
LEAD_SAME = 1.12   # шаг строк отличается меньше - размер букв тот же
SHOUT, QUIET = 1.3, 1.2     # во столько раз крупнее или мельче остальных - в оригинале это сделано нарочно

# ---------- раскладка ----------
def _letters(s): return sum(c.isalpha() for c in s)

def _breaks_ok(t, e):
    """Перенос внутри слова: один на слово, от трёх букв с каждой стороны."""
    for b in e[1:-1]:
        if not t.shy[b-1]: continue
        a, z = b-1, b+1
        while 'glue' in t.words[a]: a -= 1
        while z < t.n and 'glue' in t.words[z]: z += 1
        if _letters(''.join(t.P[a:b])) < 3 or _letters(''.join(t.P[b:z])) < 3: return False
        if any(t.shy[c-1] and a < c < z and c != b for c in e[1:-1]): return False
    return True

def _splits(t, B, cap, lead):
    """Все разбивки короткой реплики; для длинной - отобранные раскладчиком скилла."""
    if t.br: return [tuple(sorted({0, *t.br, t.n}))]
    if t.n > 14:
        full = t.w(0, t.n); E = {e for e, _ in Y.candidates(t, B, cap, lead, B.rect)}
        for lim in full/np.linspace(1.2, 11, 40):                                                 # строки примерно равной длины
            e = [0]
            for b in range(1, t.n):
                if t.w(e[-1], b+1) > lim: e.append(b)
            E.add((*dict.fromkeys(e), t.n))
        return list(E)
    return [(0, *c, t.n) for m in range(min(t.n, 8)) for c in itertools.combinations(range(1, t.n), m)]

def _score(t, e, B, cap, lead, see, half, cy):
    """Меньше - лучше. Форма, воздух, цена разрывов."""
    w = np.array([t.w(a, b) for a, b in zip(e, e[1:])])*cap; m = len(w); off = (np.arange(m)-(m-1)/2)*lead; h = (m-1)*lead+cap
    room = np.minimum(see(cy+off-cap/2), see(cy+off+cap/2)); dots = [re.search(r'(\.{2,}|\u2026)?$', t.P[b-1]).group() for b in e[1:]]
    soft = np.array([.6*t.F.width([(d, False, False)])*cap if d else 0. for d in dots])                # многоточие почти не имеет веса
    side = float(((room-w+soft)/2).min())/cap; top = (half-h/2)/cap
    q = 20*max(0, h/(2*half)-1)+2.2*max(0, AIR-side)+1.5*max(0, AIR-top)+6*max(0, AIR_MIN-side)+6*max(0, .8*AIR_MIN-top)                       # воздух по бокам и сверху
    q += .4*abs(math.log(max(w.max(), cap)/h/(1.4*float(see(cy))/(2*half))))*(t.n > 1)+.1*m      # пропорции как у бабла, чуть шире; лишние строки не нужны
    if m > 2:
        q += 2*sum(max(0, min(w[:i].max(), w[i+1:].max())-w[i]) for i in range(1, m-1))/w.max()       # «талия» посередине
        q += 1.2*max(0, max(w[0], w[-1])/w.max()-.92)                                                # край длиннее середины
    q += .8*max(0, .35-w[-1]/w.max())+.5*max(0, .35-w[0]/w.max())                                 # огрызок в одну-две буквы
    for a, b in zip(e, e[1:]):
        if b == t.n: continue
        q += 1. if t.shy[b-1] else .9*max(0, t.q[b-1])
        few = _letters(''.join(t.P[a:b]))
        if t.shy[b-1] and few < 5 and t.n > b+1: q += 1.                                          # «При-» отдельной строкой
        elif m > 2 and few < 3: q += 1.                                                           # «Ну,» отдельной строкой
    return q

def _fit(t, B, F, cap, lead):
    see, _, _, half, cy = Y._profile(B, F); c = []
    for e in _splits(t, B, cap, lead):
        q = _score(t, e, B, cap, lead, see, half, cy) if _breaks_ok(t, e) else None
        if q is not None: c.append((q, e))
    if not c: c = [(9., (0, t.n))]
    if os.environ.get('COMIC_DEBUG'): print(*[f"    {q:.2f} {' / '.join(X.plain(t.words[a:b]) for a, b in zip(e, e[1:]))}" for q, e in sorted(c)[:5]], sep='\n')
    best = None
    for q, e in sorted(c)[:8]:
        L = [t.words[a:b] for a, b in zip(e, e[1:])]; g, x, y = X._spot(L, F, B, cap, lead, .9*AIR_MIN*cap, 1.4)
        w = [t.w(a, b)*cap for a, b in zip(e, e[1:])]; part = max(v/max(1, float(see(y+(i-(len(w)-1)/2)*lead))) for i, v in enumerate(w)); q += 3*max(0, .8*AIR_MIN-g/cap)                 # тут место по углам строк, оно строже глаза; точный зазор меряет приёмка
        r = dict(q=q, gap=g, air=g/cap, x=x, y=y, lines=L, cap=cap, lead=lead, part=part, s=1., ok=g >= .75*AIR_MIN*cap)
        if best is None or q < best['q']: best = r
    best['q'] *= .8                                                                             # шкала замечаний скилла
    return best

def _seen_size(R):
    """Во сколько раз буквы реплики в оригинале крупнее или мельче, чем у остальных; 1 - такие же. Должны сойтись низкие буквы и высокие: по одной средней высоте
    криком выглядят «they ARE» и «They're», а шёпотом - «tomorrow», где почти нет высоких букв. Слипшиеся буквы («ffl») тоже выглядят высокими,
    поэтому размер подтверждает ещё и шаг строк: на него слипание не влияет."""
    top = np.array([[np.percentile(r['M']['hs'], k) for k in (30, 90)] if r['M'] and r['M']['n'] > 2 else [np.nan]*2 for r in R]); ok = np.isfinite(top[:, 0])
    if not ok.any(): return [1.]*len(R)
    why = np.array([bool(r['o'].get('why')) for r in R]); base = lambda m: m & ~why if (m & ~why).any() else m                       # сравниваем с обычными репликами, крик в расчёт не идёт
    k = top/np.median(top[base(ok)], 0); L = np.array([r['M']['lead'] if r['M'] and r['M']['rows'] > 1 and r['M']['lead'] else np.nan for r in R]); L = L/np.median(L[base(np.isfinite(L))]) if np.isfinite(L).sum() > 1 else L*np.nan
    k = [(1., 1.) if abs(math.log(l)) < math.log(LEAD_SAME) else v for v, l in zip(k, np.where(np.isfinite(L), L, 9.))]                 # строки идут с обычным шагом - значит, и буквы обычные
    return [float(min(a, b)) if min(a, b) >= (1.1 if w else SHOUT) else float(max(a, b)) if max(a, b) <= 1/(1.1 if w else QUIET) else 1. for (a, b), w in zip(k, why)]      # причина названа - верим и меньшей разнице

def _own_size(R):
    """Кегль один на всю страницу. Свой размер - только у реплики, где названа причина: why='крик'."""
    return [k if r['o'].get('why') else 1. for r, k in zip(R, _seen_size(R))]

def _page(items, cap, lead, low=None, fixed=(), own=None, last=(), how=None, V=None):
    """Замена layout.page: размер оригинала у всех. Берётся первый вариант текста, который влез. last - реплики, которым разрешено уменьшиться."""
    out = []; how = [] if how is None else how; V = [] if V is None else V
    for i, (vs, B, F, z) in enumerate(items):
        m = B.mask & ~B.wall; m = m if m.any() else B.mask; B.dt = T._dt(m); B.ch = X._chords(m, B.center)
        c = cap*(z if i in fixed else F.k)*(own[i] if own else 1.); TT = [X_text(v, F) for v in vs]
        def at(k):
            r = []
            for j, t in enumerate(TT): f = _fit(t, B, F, c*k, (F.step or lead)*c*k); f.update(v=j, s=k); r.append(f)
            return next((f for f in r if f['ok']), None) or min(r, key=lambda f: f['q'])
        f = at(1.); how.append((F, c, (F.step or lead)*c)); V.append(vs)
        if i in last and type(last[i]) is float: f = at(last[i])                                   # кегль уже подобран при перерисовке бабла
        elif i in last:
            for k in np.arange(.97, SHRINK-.001, -.03):
                if f['ok']: break
                f = at(round(float(k), 2))
        out.append(f)
    return out, 1., None
X_text = Y.Text

@contextlib.contextmanager
def _patched(seen):
    page, style, read = Y.page, P._style, P._read
    def keep(*a): R = read(*a); seen['R'] = R; seen['clean'] = a[1].copy(); return R
    def note(R): U = [r for r in R if not r.get('o', {}).get('why') and r['M']]; g = style(U or R); seen['cap'] = g['cap']; return g      # общий размер - по обычным репликам
    def lay(*a, **k): seen['how'], seen['V'] = [], []; q = _page(*a, **k, how=seen['how'], V=seen['V'], own=[1. if i in seen['exact'] else k for i, k in enumerate(_own_size(seen['R']))], last={i: r['o']['shrink'] for i, r in enumerate(seen['R']) if r['o'].get('shrink')}); seen['v'] = [(f['v'], f['s'], len(f['lines'])) for f in q[0]]; return q
    Y.page, P._style, P._read = lay, note, keep
    try: yield
    finally: Y.page, P._style, P._read = page, style, read

# ---------- крайний случай: перерисовать бабл ----------
def _gutter(im):
    """Поле между кадрами: светлое и ровное, соединённое с краем страницы."""
    m = (im.min(2) > 244).astype(np.uint8); m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)); _, l = cv2.connectedComponents(m); e = np.unique(np.r_[l[0], l[-1], l[:, 0], l[:, -1]])
    return np.isin(l, e[e > 0])

def _grow(im, B, others, k):
    """Бабл в k раз больше. Хвостик и буквы не трогаются, обводка (если была) проводится заново той же толщины, рамка кадра не перекрывается.
    -> (страница, сколько рисунка закрыто, px) | None, если упёрлись в соседний бабл или в рамку."""
    H, W = im.shape[:2]; el = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*n+1,)*2); u8 = lambda m: m.astype(np.uint8); r = max(3, int(.22*T._dt(B.mask).max()))
    core = cv2.morphologyEx(u8(np.pad(B.mask, r+2)), cv2.MORPH_OPEN, el(r))[r+2:-r-2, r+2:-r-2]; near = lambda n: cv2.dilate(u8(B.full), el(n)) > 0; cx, cy = B.center
    dark = im.max(2) < 110; rim = dark[near(3) & ~near(1)].mean() > .55; t = 0
    if rim: line = near(10) & dark & ~B.full; t = max(1, int(round(2*np.percentile(T._dt(line)[line & near(4)], 90)))); col = np.percentile(im[line], 25, axis=0)
    gut = _gutter(im) & ~near(4); gut = gut if not (_gutter(im) & near(5)).any() or not (B.full & _gutter(im)).any() else np.zeros_like(gut); wall = np.zeros((H, W), bool)
    for o in others: wall |= o & ~B.full
    wall = cv2.dilate(u8(wall), el(t+3)) > 0; stop = wall | (cv2.dilate(u8(gut), el(t+4)) > 0) & ~near(t+1)
    for dx, dy in sorted(((a, b) for a in range(-12, 13, 2) for b in range(-12, 13, 2)), key=lambda v: v[0]**2+v[1]**2):      # мешает рамка - чуть сдвинуть
        M = np.float32([[k, 0, cx*(1-k)+dx], [0, k, cy*(1-k)+dy]]); a = np.clip((cv2.GaussianBlur(cv2.warpAffine(core.astype(np.float32), M, (W, H), flags=cv2.INTER_LINEAR), (0, 0), 1.2)-.5)*2.6+.5, 0, 1); new = a > .5
        if (core.astype(bool) & ~new).sum() <= .002*core.sum() and not (new & stop).any(): break
    else: return None
    res = im.astype(np.float32); ink = cv2.dilate(u8(B.ink), np.ones((5, 5), np.uint8)) > 0
    if rim: b = cv2.GaussianBlur(cv2.dilate(a, el(t)), (0, 0), .5)*~B.full; res = res*(1-b[..., None])+np.float32(col)*b[..., None]
    a = np.where(ink, 0, a); res = res*(1-a[..., None])+np.float32(B.bg)*a[..., None]; return np.clip(res+.5, 0, 255).astype(np.uint8), int((new & ~B.full).sum())

def _try(seen, i, v, s, clean=None):
    """Одна реплика на пустом бабле: для объяснительной."""
    r, F, cap, lead = seen['R'][i], *seen['how'][i]; B = r['B']; f = _fit(X_text(seen['V'][i][v], F), B, F, cap*s, lead*s); im = (seen['clean'] if clean is None else clean).copy(); X.draw(im, f, F, r['col']); return im, f

def _air(f, F, B):
    """Зазор до края по нарисованным буквам, как в приёмке."""
    im = np.full((*B.mask.shape, 3), 255, np.uint8); X.draw(im, f, F, (0, 0, 0)); k = im.min(2) < 165; return float(T._dt(B.mask)[k].min())/f['cap'] if k.any() else 0.

def _explain(before, seen, i, final, B1, k, path, s1=1.):
    """Объяснительная: оригинал -> все попытки -> итог."""
    from PIL import Image, ImageDraw
    B = seen['R'][i]['B']; y, x = np.where(B1.mask | B.mask); p = 14; q = np.s_[max(0, y.min()-p):y.max()+p, max(0, x.min()-p):x.max()+p]; z = 300/max(before[q].shape[:2]); cell = []
    for v in range(len(seen['V'][i])):
        for s in (1., SHRINK):
            im, f = _try(seen, i, v, s); cell.append((im[q], f'Не вышло: вариант {v+1}, кегль {s:.0%}', f"до края {max(0, f['air']):.1f} высоты буквы, нужно {AIR_MIN:.0f}" if f['air'] < .75 else 'стало терпимо, но мелко', (176, 52, 44)))
    cell = [(before[q], 'Оригинал', '', (60, 60, 60)), *cell, (final[q], f'Итог: бабл больше в {k:.2f} раза', 'кегль как на всей странице' if s1 == 1 else f'кегль {s1:.0%} от страницы', (36, 120, 70))]
    n = min(3, len(cell)); w = 340; h = int(before[q].shape[0]*z)+84; A = Image.new('RGB', (n*w+20, -(-len(cell)//n)*h+20), (246, 244, 238)); d = ImageDraw.Draw(A)
    def put(x, y, t, sz, c):
        for g, u, _ in T._font('comic-relief:400', sz).runs(t): d.text((x, y), u, font=g, fill=c, anchor='ls'); x += g.getlength(u)
    for j, (im, t, u, c) in enumerate(cell):
        a = Image.fromarray(im).resize((int(im.shape[1]*z), int(im.shape[0]*z)), Image.LANCZOS); x0, y0 = 20+j % n*w, 20+j//n*h; A.paste(a, (x0, y0)); put(x0, y0+a.height+24, t, 17, c); put(x0, y0+a.height+46, u, 15, (90, 90, 90))
    A.save(path)

# ---------- приёмка ----------
def _ink(im, B, clean):
    """Буквы внутри бабла: всё, чем страница отличается от клина."""
    return (np.abs(im.astype(int)-clean.astype(int)).max(2) > 90) & B.mask

def _xh(k):
    """Высота строчных букв в каждой строке: полоса, где краски больше всего. По отдельным буквам мерить нельзя: в курсиве они слипаются."""
    k = cv2.resize(k.astype(np.float32), None, fx=4, fy=4, interpolation=cv2.INTER_LINEAR) > .5; p = k.sum(1); e = np.flatnonzero(np.diff(np.r_[0, p > .15*np.percentile(p[p > 0], 85), 0])) if p.any() else []; out = []      # хвостики «р», «у», «й» не склеивают строки
    for a, b in zip(e[::2], e[1::2]):
        x = np.flatnonzero(k[a:b].any(0))
        if b-a > 16 and np.ptp(x) > 2.5*(b-a): out.append((np.ptp(np.flatnonzero(p[a:b] > .45*np.percentile(p[a:b], 85)))+1)/4)     # короткая строка меряется неточно
    return out

def check(src, res, seen, font='', yours=False):
    """Меряет готовую страницу, а не то, что раскладчик думает о себе."""
    im = T.load(src)[0]; cap = seen['cap']; rows = []; A, Z = [], []
    for r, (v, s, n) in zip(seen['R'], seen['v']):
        B = r['B']; k0 = _ink(im, B, seen['clean']); k = _ink(res, B, seen['clean']); t = r['t'][v].replace('/', ' ')
        if not k.any(): rows.append((t, 0, 0, ['ТЕКСТА НЕТ'], 0)); continue
        A += list(_xh(k0)) if s == 1 else []; Z += list(_xh(k)) if s == 1 else []; y, x = np.where(k); d = cv2.distanceTransform(np.pad(B.mask, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
        c = cap*s; air = float(d[k].min())/c; was = float(d[k0].min())/c if k0.any() else AIR_MIN; off = math.hypot((x.min()+x.max())/2-B.center[0], (y.min()+y.max())/2-B.center[1])/c; bad = []
        need = min(AIR_MIN, was)
        if n == 1: need = min(need, (B.mask[:, int(B.center[0])].sum()-np.ptp(y)-1)/2/c)                # одна строка в низком бабле: сверху и снизу больше места не бывает
        if air < .85*need: bad.append('не влезает: '+('СПРОСИ пользователя, можно ли перефразировать, и предложи 2-3 варианта короче' if yours else 'перефразируй короче'))
        if off > OFF_MAX and not B.cut: bad.append('не по центру')
        t += f' [кегль {s:.0%}]' if s < 1 else ''; rows.append((t, air*s, off*s, bad, was*s))
    size = float(np.median(Z)/np.median(A)) if A and Z else 1.; ok = size >= SIZE_MIN and not any(v[3] for v in rows)
    print(f'\nПРИЁМКА\n  шрифт {font} (строка «шрифт hand» выше - подбор скилла, он тут не используется)\n  размер букв {size:.0%} от оригинала'+('' if size >= SIZE_MIN else '  <- МЕЛКО'))
    for t, air, off, bad, was in rows: print(f"  {'!' if bad else '+'} {t[:34]:34} воздух {air*cap:4.1f} px (было {was*cap:4.1f}), сдвиг {off*cap:3.1f} px"+('  <- '+', '.join(bad) if bad else ''))
    for t, s in ((r['t'][v], s) for r, (v, s, _) in zip(seen['R'], seen['v'])):
        if s < 1: print(f'  КРАЙНЯЯ МЕРА: «{t}» мельче остальных, {s:.0%}. Скажи об этом пользователю и предложи вариант короче')
    base = max(c*s for r, (_, c, _), (_, s, _) in zip(seen['R'], seen['how'], seen['v']) if not r['o'].get('why')) if any(not r['o'].get('why') for r in seen['R']) else cap; odd = 0
    for r, (v, s, _), (_, c, _), k in zip(seen['R'], seen['v'], seen['how'], _seen_size(seen['R'])):
        why = r['o'].get('why'); t = r['t'][v][:40]
        if why: odd += 1; print(f'  исключение: «{t}» {c*s/base:.0%} от остальных, причина: {why}'+('' if abs(c*s/base-1) > .05 else ' - но в оригинале буквы обычные, размер не изменён'))
        elif k != 1: print(f'  заметь: «{t}» в оригинале {k:.0%} от остальных, набрано как все. Это крик, шёпот или другая причина - добавь why=\'...\'')
    print('  кегль: '+('один на всю страницу' if not odd else f'один на всю страницу, исключений: {odd}')+(', есть уменьшенные' if any(v[1] < 1 for v in seen['v']) else ''))
    print('  ИТОГ: '+('можно отдавать' if ok else 'ЧЕРНОВИК, не отдавать')); return ok, rows, size

def _only_comic(src, text, sure):
    """Режим только для комиксов. Манга - manga.py, вебтун и другие письменности - page.run."""
    im = T.load(src)[0]; h, w = im.shape[:2]; a = cv2.resize(im, None, fx=min(1, 400/w), fy=min(1, 400/w), interpolation=cv2.INTER_AREA).astype(int)
    words = ''.join(t for q in text for t in ([q[0]] if isinstance(q[0], str) else q[0]))
    if h > TALL*w: raise SystemExit('Это лента вебтуна, а режим комикса только для комиксов: запусти page.run')
    if np.percentile(a.max(2)-a.min(2), 95) < GREY and not sure: raise SystemExit('Страница чёрно-белая. Манга - режим манги, references/manga.md. Точно чёрно-белый комикс, а не манга - добавь sure=True')
    if any(c.isalpha() and not unicodedata.name(c, '').startswith(('LATIN', 'CYRILLIC')) for c in words): raise SystemExit('Режим комикса проверен только на латинице и кириллице: запусти page.run')

def _last_resort(q, yours):
    """Не пускает к крайним мерам, пока не исчерпаны нормальные: переносы (делаются сами) и перефраз."""
    o = q[2] if len(q) > 2 else {}; n = 1 if isinstance(q[0], str) else len(q[0]); name = q[0] if isinstance(q[0], str) else q[0][0]
    if o.get('cap') and not o.get('why'): raise SystemExit(f'«{name}»: кегль на странице один. Своя высота букв - только с причиной, например why=\'крик\'')
    if o.get('redraw') and not o.get('shrink'): raise SystemExit(f'«{name}»: переделывать бабл рано, сначала shrink=True')
    if not o.get('shrink'): return
    need = TRY_REDRAW if o.get('redraw') else TRY_SHRINK; what = 'переделывать бабл' if o.get('redraw') else 'уменьшать'
    if yours and not o.get('refused') and n < 2: raise SystemExit(f'«{name}»: {what} рано. Перевод дал пользователь: предложи ему 2-3 варианта короче. Отказался менять слова - добавь refused=True')
    if not o.get('refused') and n < need: raise SystemExit(f'«{name}»: {what} рано, вариантов {n}, а нужно хотя бы {need}, каждый короче прежнего')
    if o.get('refused') and not yours: raise SystemExit(f'«{name}»: refused=True - только когда перевод дал пользователь (yours=True) и он отказался менять слова')

def comic(src, text, out=None, lang=None, font='comic-relief:400', wide=.95, yours=False, sure=False, **kw):
    """Те же параметры, что у page.run; yours=True - перевод дал пользователь; sure=True - чёрно-белая страница точно комикс, а не манга.
    -> dict(ok, file, rows, size, notes)"""
    out = out or os.path.splitext(os.path.basename(src))[0]; seen = dict(exact={i for i, q in enumerate(text) if len(q) > 2 and q[2].get('cap')})      # у этих высота букв задана точно
    if kw.get('scale', 1) != 1 or kw.get('dry'): raise SystemExit('В режиме комикса нет scale и dry: для них запусти page.run')
    _only_comic(src, text, sure)
    for q in text: _last_resort(q, yours)
    go = lambda f, txt: P.run(f, text=txt, out=out, lang=lang, font=font, wide=wide, **kw)
    with _patched(seen): res = go(src, text)
    ok, rows, size = check(src, res, seen, font, yours); notes = []
    want = [i for i, q in enumerate(text) if rows[i][3] and len(q) > 2 and q[2].get('redraw')]
    if want: src, res, ok, rows, size, notes = _redraw(src, text, want, go, seen, out, font, yours)
    f, d = f'{out}_{T.LANG}.png', f'{out}_{T.LANG}_ЧЕРНОВИК.png'
    if os.path.exists(d): os.remove(d)
    if not ok: os.replace(f, d)
    return dict(ok=ok, file=f if ok else d, rows=rows, size=size, notes=notes)

def _redraw(src, text, want, go, seen, out, font, yours):
    """Увеличить баблы, где не помогло ничего: шаг за шагом и как можно меньше. Кегль при этом может остаться уменьшенным: портить рисунок хуже."""
    import tempfile
    im, meta, raw = P.E.load(src); page = raw.copy(); notes = []; old = dict(seen); big = {}; txt = list(text)
    for i in want:
        B = seen['R'][i]['B']; others = [r['B'].mask for j, r in enumerate(seen['R']) if j != i]; F, c, lead = seen['how'][i]; done = None
        for k in np.arange(1.04, GROW+.001, .04):
            g = _grow(page, B, others, float(k))
            if g is None: break
            C = P.M_.balloon(g[0], text[i][1]); m = C.mask & ~C.wall; C.dt = T._dt(m); C.ch = X._chords(m, C.center); done = next(((k, *g, v, z) for z in (1., .95, .9, .85, SHRINK) for v, t in enumerate(seen['V'][i]) if (f := _fit(X_text(t, F), C, F, c*z, lead*z))['ok'] and _air(f, F, C) >= .95*AIR_MIN), None)
            if done: break
        if done is None: notes.append((i, None)); print(f"  ! «{seen['R'][i]['t'][0]}»: увеличить бабл нельзя, мешает соседний или нужно больше, чем в {GROW} раза"); continue
        page = done[1]; big[i] = done; q = text[i]; txt[i] = (q[0] if isinstance(q[0], str) else q[0][done[3]], *q[1:2], {a: b for a, b in q[2].items() if a != 'redraw'} | dict(shrink=done[4]))
    if not big: ok, rows, size = False, [], 0; ok, rows, size = check(src, T.load(f'{out}_{T.LANG}.png')[0], seen, font, yours); return src, None, ok, rows, size, notes
    with tempfile.TemporaryDirectory() as t:
        new = os.path.join(t, 'page.png'); T.save(page, new, meta)
        with _patched(seen): res = go(new, txt)
        ok, rows, size = check(new, res, seen, font, yours)
    for i, (k, _, px, *_) in big.items():
        path = f'{out}_объяснение_{i+1}.png'; _explain(im, old, i, res, seen['R'][i]['B'], k, path, seen['v'][i][1]); notes.append((i, path))
        print(f"\nПРЕДУПРЕДИ ПОЛЬЗОВАТЕЛЯ: бабл «{seen['R'][i]['t'][0]}» перерисован, больше в {k:.2f} раза, закрыто {px} px рисунка вокруг.\n  Объясни почему и приложи {path}")
    return src, res, ok, rows, size, notes
