"""Страница комикса: run() - клин и тайп, zoom() - увеличенный участок с сеткой координат."""
import os, re, time
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
import core as T, lang as G, balloon as U, measure as M_, lettering as X, layout as Y, clean as C, sfx as S, mark, enhance as E

def say(*a): print(*a, flush=True)

def zoom(src, box=None, out='zoom.png', k=None, step=None):
    """Участок страницы с сеткой: подписи - координаты файла."""
    im = T.load(src)[0] if isinstance(src, str) else src; H, W = im.shape[:2]; x0, y0, x1, y1 = box or (0, 0, W, H); x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1); k = k or max(1., min(4., 1500/max(x1-x0, y1-y0))); step = step or next(s for s in (10, 20, 50, 100, 200, 500) if s*k >= 70); a = Image.fromarray(im[y0:y1, x0:x1]).resize((round((x1-x0)*k), round((y1-y0)*k)), Image.LANCZOS); d = ImageDraw.Draw(a, 'RGBA'); f = ImageFont.load_default(15)
    for ax, lo, hi in ((0, x0, x1), (1, y0, y1)):
        for v in range(-(-lo//step)*step, hi, step):
            p = (v-lo)*k; d.line([(p, 0), (p, a.height)] if ax == 0 else [(0, p), (a.width, p)], fill=(0, 255, 255, 110)); d.text((p+2, 1) if ax == 0 else (2, p+1), str(v), font=f, fill=(255, 255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0, 255))
    a.save(out); say(f'{out}: сетка через {step}px')

# ---------- реплики ----------
def _style(R):
    """Общий стиль страницы: заглавные или строчные, высота буквы, шаг строк, толщина, наклон."""
    A = [r['M'] for r in R if r['M']] or [dict(cap=12, xh=12, rows=1, lead=20, stroke=1.7, wide=.8, curve=np.zeros(len(M_.KS)), tilt=0., lower=False, n=1, hs=np.array([12.]), body=np.zeros(0), first=1.)]; H = np.concatenate([m['hs'] for m in A]); xh = float(np.median(H)); up = H[(H > 1.17*xh) & (H < 1.9*xh)]; big = [m for m in A if m['n'] >= 8]
    two = lambda m: (lambda t: len(t) > 1 and .1 < len(t)/len(m['hs']) < .5 and np.std(t) < .1*np.mean(t))(m['hs'][m['hs'] > 1.17*np.median(m['hs'])]); low = len(H) >= 25 and len(big) > 0 and len(up) > 0 and np.mean([two(m) for m in big]) > .6; sm = M_.small_letters(A); low = low or sm is not None; cap = sm or (float(np.median(up)) if low else xh)
    tall = lambda m: max(m['cap'], m['xh']*cap/xh if m['n'] >= 6 else cap) if low and m['xh'] < 1.2*xh else m['cap']; ld = [m['lead'] for m in A if m['lead'] and m['rows'] > 1]; lead = float(np.clip(np.median(ld)/cap if ld else 9, *Y.LEAD)); base = [m for m in A if m['tilt'] < .12]; base = base if sum(m['n'] for m in base) > 14 else A
    med = lambda f: float(np.median([f(m) for m in base for _ in range(max(1, m['n']))])); return dict(A=A, low=low, cap=cap, xh=xh, lead=lead, tall=tall, thin=med(lambda m: m['stroke']/tall(m)), wide=float(np.average([m['wide'] for m in base], weights=[m['n'] for m in base])), tilt=med(lambda m: m['tilt']))

def _read(im, clean, items, common, log, raw):
    """Найти баблы, снять стиль, стереть буквы."""
    R = []
    for it in items:
        t, sd, o = (*it, {}) if len(it) == 2 else it; o = {**common, **o}; t = [t] if isinstance(t, str) else list(t); B = M_.balloon(im, sd, o.get('tol', 26), o.get('limit')); ink = B.ink; M = M0 = None; col = (12,)*3 if np.mean(B.bg) > 110 else (255,)*3
        if ink.any():
            col = M_._color(im, ink, B.bg); hold = M_.strokes(im, B, col); ink = ink & ~hold; B.mask = B.mask & ~hold; M, M0 = [M_.metrics(M_._only_letters(ink), M_._alpha(a, B.bg, col)) for a in (im, raw)]; k = (cv2.dilate(ink.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & (B.full | ink) & ~(cv2.dilate(hold.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0); flat = np.abs(im[B.mask & ~k].astype(int)-B.bg).max(1)
            if len(flat) and np.percentile(flat, 95) < 7: clean[k] = B.bg
            else: T.fill_smooth(clean, k)
        if not M or M['n'] < 3 and sum(c.isalpha() for c in t[0]) >= 8: log.append(f'ТОЧКА МИМО? «{t[0][:24]}» {sd}: букв оригинала тут почти нет, проверь координаты')
        for b in o.get('erase', ()): x0, y0, x1, y1 = map(int, b); clean[y0:y1, x0:x1] = B.bg
        if o.get('center'): B.center = tuple(o['center'])
        R.append(dict(t=t, B=B, o=o, M=M, M0=M0, col=col, sd=sd))
    if not _style(R)['low'] and all(r['M0'] for r in R) and _style([dict(M=r['M0']) for r in R])['low']:      # чистка чуть сгладила буквы, и строчные не узнались: стиль берём по нетронутой странице
        for r in R: r['M'] = r['M0']
    for i, a in enumerate(R):                                                     # две точки попали в один бабл
        for b in R[:i]:
            if a['B'].ink.any() and (a['B'].ink & b['B'].ink).sum() > .5*a['B'].ink.sum(): log.append(f"  ! ОДИН БАБЛ у «{b['t'][0][:20]}» и «{a['t'][0][:20]}»: одна из точек мимо, проверь координаты")
    _rest(im, clean, R, log); U.divide([r['B'] for r in R if not r['o'].get('center')]); return R

def _rest(im0, clean, R, log):
    """Строки оригинала, которые не попали в найденный блок, но стоят в том же бабле, и буквы, вылезшие за его край: тоже стереть. Чужие реплики не трогаются."""
    mine = np.zeros(im0.shape[:2], np.uint8)
    for r in R: mine |= r["B"].ink.astype(np.uint8)
    mine = cv2.dilate(mine, np.ones((5, 5), np.uint8)) > 0; H, W = mine.shape
    for t, B, M, col in [(r["t"][0], r["B"], r["M"], r["col"]) for r in R]:
        if not M or M['n'] < 3 or B.box is None: continue
        y, x = np.where(B.mask); h = max(M['cap'], M['xh']); p = int(2*h)+4; q = np.s_[max(0, y.min()-p):y.max()+p+1, max(0, x.min()-p):x.max()+p+1]; im = im0[q].astype(int); C = np.abs(im-np.array(col)).max(2) < 90; own = B.ink[q]; d = C & (np.abs(im-B.bg).max(2) > 45); n, l, s, _ = cv2.connectedComponentsWithStats((d | own).astype(np.uint8), connectivity=8); hug = cv2.morphologyEx(np.pad(B.mask[q], 30).astype(np.uint8), cv2.MORPH_CLOSE, U.EL(max(3, int(.8*h))))[30:-30, 30:-30] > 0; w = T._dt(own)[own].max(); near = np.bincount(l[mine[q]], minlength=n); Z = []
        for i in range(1, n):
            a, b, c, e, g = s[i]
            if near[i] or not .4*h < e < 2.3*h or c > 2.3*h or g < 6: continue
            v = np.s_[max(0, b-2):b+e+2, max(0, a-2):a+c+2]; m = l[v] == i; th = T._dt(m).max(); rim = (cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & ~(cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0); lit_ = float((np.abs(im[v]-B.bg).max(2)[rim] < 30).mean()) if rim.any() else 0
            if .4*w < th < 2.6*w: Z.append((i, a, b, a+c, b+e, m.sum() <= 1.05*(m & hug[v]).sum() and lit_ > .6, lit_))
        L = [z for z in Z if z[5]]; new = set(); left = set(range(len(L)))
        while left:                                                           # строка: соседи по высоте, стоящие рядом
            g = [left.pop()]; k = 0
            while k < len(g):
                a = L[g[k]]; k += 1
                for j in list(left):
                    b = L[j]
                    if min(a[4], b[4])-max(a[2], b[2]) > .4*min(a[4]-a[2], b[4]-b[2]) and max(a[1], b[1])-min(a[3], b[3]) < 1.3*h: g.append(j); left.discard(j)
            if len(g) > 2 or len(g) == 2 and all(L[j][4]-L[j][2] > .7*h for j in g): new |= {L[j][0] for j in g}
        if new: log.append(f'«{t[:20]}»: в этом же бабле был ещё текст ({len(new)} букв), стёрт. Проверь, что перевод его включает; если это другая реплика - дай ей свою точку')
        I = [tuple(s[i, :4]) for i in np.unique(l[own]) if i and s[i, 3] > .4*h]; I = [(a, b, a+c, b+e) for a, b, c, e in I]; out = []; k = True
        while k:                                                              # продолжение строки за краем бабла: буква хоть частью на его фоне
            k = [z for z in Z if z[0] not in new and z[0] not in out and z[6] > .12 and .45*h < z[4]-z[2] < 1.35*h and any(min(z[4], b[3])-max(z[2], b[1]) > .7*min(z[4]-z[2], b[3]-b[1]) and -2 < max(z[1], b[0])-min(z[3], b[2]) < .75*h for b in I)]; out += [z[0] for z in k]; I += [z[1:5] for z in k]
        if not new and not out: continue
        f = np.zeros((H, W), bool); f[q] = np.isin(l, list(new)); u = np.zeros((H, W), bool); u[q] = np.isin(l, out); dots = np.zeros((H, W), bool)
        if new: ys, xs = np.where(f); dq = np.isin(l, [i for i in range(1, n) if not near[i] and s[i, 3] < .5*h and s[i, 2] < .6*h and s[i, 4] > 2]); dots[q] = dq & hug; b = np.zeros((H, W), bool); b[max(0, ys.min()-int(.4*h)):ys.max()+int(.5*h), max(0, xs.min()-int(3.5*h)):xs.max()+int(3.5*h)] = True; f |= dots & b
        for i in out:                                                         # точка над i той же строки
            a, b, c, e = s[i, :4]; u[q] |= np.isin(l, [j for j in range(1, n) if s[j, 3] < .4*h and s[j, 2] < .5*h and s[j, 4] > 2 and a-.4*h < s[j, 0] and s[j, 0]+s[j, 2] < a+c+.6*h and b-.7*h < s[j, 1] and s[j, 1]+s[j, 3] < b+e+.3*h])
        for m, art in ((f, False), (u, True)):
            if not m.any(): continue
            k = cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            if art: T.fill_smooth(clean, k); log.append(f'«{t[:20]}»: буквы оригинала выходят за край бабла ({len(out)}), стёрты с рисунка')
            else: clean[k] = B.bg
        B.ink = B.ink | f | u; mine |= cv2.dilate((f | u).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0

def _set(im, R, log):
    g = _style(R); cap, low = g['cap'], g['low']; hand, wide, tilt = M_.match_hand(dict(cap=cap, stroke=g['thin']*cap, wide=g['wide'], tilt=g['tilt'])); hand = G.font(T.LANG, float(hand.split(':')[1])); I = []; fonts = {}
    for r in R:
        o, M, B = r['o'], r['M'], r['B']; own = 'font' not in o; nm = o.get('font', hand); hd = nm.startswith('hand'); sl = o.get('slant', 0. if G.upright(T.LANG) else tilt if own and hd else (lambda d: d if abs(d) > .08 else 0)(g['tilt']-M_.own_tilt(nm))); vert = bool(o.get('vertical')) and T.LANG in G.CJK; F = fonts.setdefault((nm, sl, vert), X.Font(nm, o.get('wide', wide if own and hd else 1.), sl, vert)); V = []; style = ''
        if own and M and M['n'] > 3 and g['tilt'] < .09:                           # вся реплика выделена в оригинале
            fat = M['stroke']/g['tall'](M)/g['thin']; style = ('*' if fat > (1.25 if low else 1.05) else '~') if M['tilt'] > .2 else '#' if fat > 1.25 else ''
        for t in r['t']:
            t = G.norm(t, T.LANG); t = Y.hyphenate(t, T.LANG) if '/' not in t else t; t = f'{style}{t}{style}' if style and not re.search('[*~#]', t) else t; V.append(t if low and o.get('caps') is not True or o.get('caps') is False else G.upper(t, T.LANG))
        z = (M['xh']/g['xh'] if low else M['cap']/cap) if M and (M['n'] > 4 or M['n'] > 2 and M['cap'] > 1.6*cap) else 1.; z = F.k*(o['cap']/cap if o.get('cap') else z if not .82 < z < 1.18 else 1.); I.append((V, U_turn(B) if vert else B, F, z))
    out, k, who = Y.page(I, cap, g['lead'], fixed=[i for i, q in enumerate(R) if q['o'].get('cap')]); log.append(f"реплик {len(R)}: шрифт {hand}, буква {k*cap:.1f}px (в оригинале {cap:.1f}), шаг строк {g['lead']:.2f}, "+('строчные' if low else 'заглавные')); boxes = []
    if who is not None: log.append(f"  мельче оригинала из-за «{R[who]['t'][0][:30]}»: дай ей вариант короче, вырастут буквы на всей странице")
    for r, q, (V, B, F, z) in zip(R, out, I):
        o = r['o']; X.draw(im, q, F, C.colour(im, o.get('color', r['col'])), [(C.colour(im, c), w) for c, w in o.get('outline', ())]); s = ' / '.join(X.plain(w) for w in q['lines']); bad = [] if q['ok'] else ['ТЕСНО']; bad += [f"мельче страницы: {q['s']:.0%}"] if q['s'] < .92*k and z < 1.3*F.k else []; bad += ['КРИВО'] if q['q'] > 1.9 else []; bad += ['НЕ ПО ЦЕНТРУ'] if np.hypot(q['x']-B.center[0], q['y']-B.center[1]) > .7*q['cap'] and not B.cut and not vert_(o) else []; bad += ['ПУСТО'] if q['part'] < .47 and q['air'] > 2.9 and sum(len(w) for w in q['lines']) > 2 else []
        log.append(f"  {'!' if bad else ' '} {s}  | воздух {q['air']:.1f}, ширина {q['part']:.0%}"+(f", вариант {q['v']+1}" if len(V) > 1 else '')+(f" <- {', '.join(bad)}" if bad else '')); m = r['B'].mask; y, x = np.where(m); boxes.append((int(x.min()), int(y.min()), int(x.max())+1, int(y.max())+1, bool(bad)))
    return boxes
U_turn = X.turn
vert_ = lambda o: bool(o.get('vertical'))

# ---------- звуки и надписи ----------
def _miss(im, Z, m, guard, log):
    """Линии сняты неточно: под ними нет букв этого цвета или буквы торчат наружу."""
    for i, o in enumerate(Z):
        p = C.poly(im.shape[:2], [np.vstack([o['top'], o['bottom'][::-1]])]) & ~guard
        if p.sum() < 60: continue
        k = C.like(im, o['color'], 30); part = (k & p).sum()/p.sum(); big = cv2.dilate(o['zone'].astype(np.uint8), U.EL(int(min(60, .5*o['tall'])))) > 0; n, l, s, _ = cv2.connectedComponentsWithStats((k & big & ~guard).astype(np.uint8), connectivity=8); part_in = np.bincount(l[o['zone']], minlength=n)/np.maximum(1, s[:, 4]); ids = [i_ for i_ in np.setdiff1d(np.unique(l[k & p & ~guard]), [0]) if part_in[i_] > .3]; left = np.isin(l, ids) & ~m; name = f"{i+1} «{o['text']}» у {tuple(int(v) for v in o['top'][0])}"
        if part < .12: log.append(f'  ! ЗВУК МИМО? {name}: между линиями почти нет цвета {o["color"]}, проверь линии и color')
        elif part > .85: log.append(f'  ! ЦВЕТ ФОНА? {name}: цвет {o["color"]} занимает всё место между линиями, возьми точку на самой букве')
        elif left.sum() > .08*(k & p).sum(): log.append(f'  ! НЕ ВСЁ СТЁРТО: {name}, буквы оригинала выходят за линии, поправь линии или добавь wipe')

def _rim(im, R, bub, cols):
    """Чёрный контур бабла: лежит поверх звуков вместе с баблом."""
    out = np.zeros(bub.shape, bool)
    for r in R:
        f = r['B'].full; d = cv2.distanceTransform((~f).astype(np.uint8), cv2.DIST_L2, 5); q = (d > 0) & (d < 2.6); far = np.abs(im.astype(int)-np.array(r['B'].bg)).max(2)
        if not q.any() or (far[q] > 110).mean() < .55: continue
        r['rim'] = True
        c = np.median(im[q & (far > 110)], 0); k = (d > 0) & (d < 7) & (np.abs(im.astype(int)-c).max(2) < 95)
        for v in cols: k &= np.abs(np.array(v)-c).max() < 60 or ~C.like(im, v, 22)
        out |= k
    return out

def _above(im, base, clean, R, bub, cols, m):
    """Вернуть баблы поверх дорисованного фона. Кромка, подкрашенная цветом стёртых букв, берёт цвет бабла."""
    a = base.astype(np.float32); edge = bub & (T._dt(bub) < 4)
    for r in R:
        w = np.float32(r['B'].bg); near = cv2.dilate(r['B'].full.astype(np.uint8), U.EL(30)) > 0
        for c in cols: v = np.float32(c)-w; d = a-w; t = np.clip((d*v).sum(2)/max(1., float((v*v).sum())), 0, 1); e = np.abs(d-t[..., None]*v).max(2); a[edge & near & (e < 45) & (e < .5*np.abs(d).max(2)) & (t > .06)] = w
    k = cv2.GaussianBlur(bub.astype(np.float32), (0, 0), .7)[..., None]; k = np.where(bub[..., None], np.maximum(k, .5), 0); k[bub & ~(cv2.dilate(m.astype(np.uint8), U.EL(2)) > 0)]  = 1
    for r in R:                                                                   # светлый бабл без чёрного контура: кромка кладётся по степени белизны, цвет букв под ней пропадает
        w = float(min(r['B'].bg))
        if r.get('rim') or w < 200: continue
        q = bub & (cv2.dilate(r['B'].full.astype(np.uint8), U.EL(30)) > 0) & (cv2.dilate(m.astype(np.uint8), U.EL(12)) > 0); lo = clean.min(2).astype(np.float32); t = np.clip((base.min(2)-lo)/np.maximum(w-lo, 1), 0, 1)
        t = np.where((w-lo) < 25, 1, t)[..., None]; a = np.where(q[..., None], np.float32(r['B'].bg), a); k = np.where(q[..., None], t, k)
    return np.clip(a*k+clean*(1-k)+.5, 0, 255).astype(np.uint8)

def _sounds(im, sfx, common):
    out = []
    for i, o in enumerate(sfx):
        o = {**common, **o}; top, bot = [np.float64(o[k]) for k in ('top', 'bottom')]; tall = float(np.median(np.hypot(*(S.along(top, np.linspace(0, 1, 9))-S.along(bot, np.linspace(0, 1, 9))).T))); n = o['text'].count('/')+1; o = {**o, 'top': top, 'bottom': bot, 'tall': tall, 'seed': o.get('seed', i+1), 'color': C.colour(im, o.get('color', 'white')), 'outline': [(C.colour(im, c), w) for c, w in o.get('outline', ())]}
        z = C.poly(im.shape[:2], [np.vstack([top, bot[::-1]])]); r = max(5, int(o.get('spread', .3)*tall/n)); o['zone'] = cv2.dilate(z.astype(np.uint8), U.EL(min(r, 60))) > 0; out.append(o)
    return out

def _sound(im, o, over, shift, log, n=0):
    H, W = im.shape[:2]; words = o['text'].split('/'); sign = o.get('sign', False); font = o.get('font', 'hand:800'); lines = S.rows(o['top'], o['bottom'], len(words)) if len(words) > 1 else [(o['top'], o['bottom'])]; ol = o['outline']; w0 = min(ol[-1][1], max(1., .04*o['tall']/len(words))) if ol else 0
    for j, (w, (t, b)) in enumerate(zip(words, lines)):
        w = G.upper(w, T.LANG) if o.get('caps', True) else w; A, K, k = S.draw((H, W), w, t, b, o['seed']+j, font, o.get('rough', 0. if sign else 1.), o.get('cut', 0.004 if sign else .035), line=w0, stretch=o.get('stretch', 1.15 if sign else 1.7))
        if k < .3: log.append(f'  ! звук {n} «{w}»: буквы сжаты до {k:.0%} ширины, слово короче')
        base = im.astype(np.float32); a = A
        if len(ol) > 1:                                                           # внешние кольца обводки
            r = 0
            for c, wd in ol[:-1][::-1]: r += wd; a = np.maximum(a, cv2.GaussianBlur(cv2.dilate(A, U.EL(max(1, round(r)))), (0, 0), .6)); 
            for c, wd in ol[:-1]: e = cv2.GaussianBlur(cv2.dilate(A, U.EL(max(1, round(r)))), (0, 0), .6)[..., None]; e = e*(1-over[..., None]); base = base*(1-e)+np.float32(c)*e; r -= wd
        kk = (K/np.maximum(A, 1e-6))[..., None]; col = np.float32(o['color'])*(1-kk)+np.float32(ol[-1][0] if ol else o['color'])*kk; A = A*(1-over)*o.get('alpha', 1.); r = base*(1-A[..., None])+col*A[..., None]
        for z, (dx, dy), ch in shift:                                              # сдвиг краски, как в оригинале
            i = 'rgb'.index(ch); M = np.float32([[1, 0, dx], [0, 1, dy]]); aa = cv2.warpAffine(A, M, (W, H))*(1-over); cc = cv2.warpAffine(col[..., i]*A, M, (W, H))*(1-over); r[..., i] = r[..., i]*(1-z)+z*(base[..., i]*(1-aa)+cc)
        im[:] = np.clip(r+.5, 0, 255).astype(np.uint8)

def run(src, text=(), sfx=(), out=None, lang=None, sound=None, keep=(), wipe=(), paint=(), shift=(), scale=1, credit=None, label=True, dry=False, **common):
    """text=[(реплика или [варианты], точка в бабле[, {опции}])]; sfx=[dict(text, top, bottom, ...)] в порядке слоёв; sound - общие опции звуков;
    keep - рисунок того же цвета: не стирать и держать поверх букв; wipe=[dict(area, color)] - стереть ещё; paint=[(место, цвет)] - под буквами ровный цвет;
    shift=[(место, (dx,dy), 'b')] - сдвиг краски у букв; scale=2 - увеличить готовую страницу вдвое, координаты прежние; dry - только показать разметку; common - общие опции реплик."""
    t0 = time.time(); E.check(scale); out = out or os.path.splitext(os.path.basename(src))[0]; T.LANG = G.code(lang) if lang else G.detect([t[0] if isinstance(t[0], str) else t[0][0] for t in text]+[o['text'] for o in sfx]); T.MISSED.clear(); im, meta, raw = E.load(src); log = [f'язык {T.LANG}, страница {im.shape[1]}x{im.shape[0]}', E.note(im.shape, scale)]
    shape = im.shape[:2]; clean = im.copy(); Z = _sounds(im, sfx, sound or {}); R = _read(im, clean, text, common, log, raw); hold = C.poly(shape, keep) if keep else np.zeros(shape, bool); bub = np.zeros(shape, bool)
    for r in R: bub |= M_.front(im, r['B']) if Z or wipe else False
    cols0 = [o['color'] for o in Z]; bub |= _rim(im, R, bub, cols0) if Z or wipe else False; guard = hold | bub; items = [(o['zone'], [o['color']]+[C.colour(im, c) for c in o.get('also', ())], sum(w for _, w in o['outline']), [c for c, _ in o['outline']]) for o in Z]+[(C.poly(shape, [q['area']]), [C.colour(im, c) for c in ([q['color']] if not isinstance(q['color'], list) else q['color'])], q.get('grow', 1), []) for q in wipe]
    m = C.mask(im, items, guard) if items else np.zeros(shape, bool)
    for a, (dx, dy), ch in shift: z = C.poly(shape, [a]); s = cv2.warpAffine((m & z).astype(np.uint8), np.float32([[1, 0, dx], [0, 1, dy]]), shape[::-1]) > 0; m |= s & ~guard
    _miss(im, Z, m, guard, log)
    if dry:                                                                       # разметка до долгой работы
        v = im.copy(); v[m] = (v[m]*.35+np.array([0, 255, 255])*.65).astype(np.uint8); v[bub] = (v[bub]*.6+np.array([255, 80, 80])*.4).astype(np.uint8); v[hold] = (v[hold]*.6+np.array([60, 255, 60])*.4).astype(np.uint8); d = Image.fromarray(v); q = ImageDraw.Draw(d)
        for i, o in enumerate(Z): q.line([tuple(p) for p in o['top']], fill=(255, 0, 0), width=3); q.line([tuple(p) for p in o['bottom']], fill=(0, 0, 255), width=3); q.text(tuple(o['top'][0]), str(i+1), fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0), font=ImageFont.load_default(18))
        d.save(f'{out}_dry.png'); say('\n'.join(log)); say(f'{out}_dry.png: голубое - сотрётся, красное - баблы, зелёное - keep; красная линия - верх букв, синяя - низ'); return
    if m.any():
        say(f'стираю надписи: {m.mean():.0%} страницы...'); base = clean.copy(); clean, how = C.fill(clean, m, [(C.poly(shape, [a]) & ~hold, C.colour(im, c)) for a, c in paint], bub); cols = sorted({c for it in items for c in it[1]}); left = C.rest(clean, m & ~(C.poly(shape, [a for a, _ in paint]) if paint else np.zeros(shape, bool)), cols, dark=sorted({c for it in items for c in it[3]})) if how == 'нейросеть' else m & False
        if left.sum() > 30: clean = C.fill(clean, left)[0]
        clean = np.where((m | bub)[..., None], clean, base) if not paint else np.where((m | bub | C.poly(shape, [a for a, _ in paint]))[..., None], clean, base); clean = _above(im, base, clean, R, bub, cols, m)
        log.append(f'фон под надписями: {how}, {time.time()-t0:.0f} с')
    res = clean.copy(); over = cv2.GaussianBlur((guard).astype(np.float32), (0, 0), .7); sh = [(cv2.GaussianBlur(C.poly(shape, [a]).astype(np.float32), (0, 0), 6), d, c) for a, d, c in shift]
    for i, o in enumerate(Z): _sound(res, o, over, sh, log, i+1)
    boxes = _set(res, R, log) if R else []
    for (a, b), c in T.MISSED.items():
        if b != 'playpen-sans': log.append(f"  ! в шрифте {a} нет «{''.join(sorted(c))}»: "+(f'взято из {b}' if b else 'выбери другой font'))
    off = mark.released(label)
    if not off: mark.put(res, [b[:4] for b in boxes]+[(int(x.min()), int(y.min()), int(x.max()), int(y.max())) for x, y in [np.vstack([o['top'], o['bottom']]).T for o in Z]], T.LANG, credit)
    if label is not True: log.append('без плашки; запись об ИИ в данных файла осталась' if off else 'плашка остаётся, см. references/label.md')
    log = list(dict.fromkeys(log)); T.save(E.upscale(clean, scale), f'{out}_clean.png', meta); T.save(E.upscale(res, scale), f'{out}_{T.LANG}.png', mark.tag(meta, credit)); _sheet(im, res, boxes, Z, f'{out}_check.png'); log.append(f'готово за {time.time()-t0:.0f} с: {out}_{T.LANG}.png, {out}_clean.png, {out}_check.png'); say('\n'.join(log)); return res

def _sheet(a, b, boxes, Z, path):
    """Слева оригинал, справа результат; ниже крупно - баблы с замечаниями."""
    H, W = a.shape[:2]; k = min(1.3, 1000/W, 1500/H); f = lambda z: cv2.resize(z, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC); rows = [np.hstack([f(a), np.full((f(a).shape[0], 12, 3), 60, np.uint8), f(b)])]
    for x0, y0, x1, y1, bad in boxes:
        if bad: p = 12; q = np.s_[max(0, y0-p):y1+p, max(0, x0-p):x1+p]; c = np.hstack([a[q], np.full((a[q].shape[0], 12, 3), 60, np.uint8), b[q]]); s = min(2.5, rows[0].shape[1]/c.shape[1]); c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC); w = rows[0].shape[1]; r = np.full((c.shape[0]+12, w, 3), 60, np.uint8); r[12:, :min(w, c.shape[1])] = c[:, :w]; rows.append(r)
    T.save(np.vstack(rows[:5]), path)
