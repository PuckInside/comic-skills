"""Страница целиком по короткому бланку. Стиль оригинала (размер, толщина, наклон, ширина букв, цвет,
инструмент звуков) измеряется сам. См. SKILL.md."""
import os, sys, math, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
from PIL import Image, ImageColor, ImageDraw
import typeset as T, bubble as U, lang as G, mark as M_, strokes as K_, fontsound as F_

SAME = dict(zip('ABCEHKMOPTX3', 'АВСЕНКМОРТХЗ')); SAME.update({c: c for c in '!?.-,…'}); T.G['…'] = (.62, [('d', [(.08+.22*i, .9), (.03+.22*i, 1.)]) for i in range(3)])
def word(s): return G.upper(s.replace(' ', ''), T.LANG).replace('...', '…')      # одинаковые на вид
def phrase(s): return G.upper(' '.join(s.split()), T.LANG).replace('...', '…')
MIRROR = {'R': 'Я', 'N': 'И'}                                                                # зеркало даёт русскую букву
NAMED = {'white': (255, 255, 255), 'black': (12, 12, 12)}

# ---------- измерение надписи ----------
KS = np.arange(-.45, .66, .02)
def _tilt_curve(q):
    """Распределение наклона вертикальных краёв букв (q - буквы в градациях, x4); кривые складываются по странице."""
    q = cv2.GaussianBlur(q, (0, 0), 1.6); gx, gy = cv2.Sobel(q, cv2.CV_32F, 1, 0), cv2.Sobel(q, cv2.CV_32F, 0, 1); m = np.hypot(gx, gy); g = (m > .35*m.max()) & (np.abs(gx) > 1e-6); h, _ = np.histogram(gy[g]/gx[g], bins=len(KS), range=(KS[0]-.01, KS[-1]+.01), weights=m[g]); return np.convolve(h, [.1, .2, .4, .2, .1], 'same')
def _tilt(c): c = c*(np.abs(KS) < .6); i = int(c.argmax()); w = np.abs(KS-KS[i]) < .07; return float((KS[w]*c[w]).sum()/max(1e-9, c[w].sum()))

def metrics(ink, alpha=None):
    """Высота заглавной, шаг строк, толщина, наклон, ширина, регистр. alpha - буквы в градациях 0..1, для точности меньше пикселя."""
    ys, xs = np.where(ink)
    if len(ys) < 12: return None
    y0, x0 = max(0, ys.min()-3), max(0, xs.min()-3); S = np.s_[y0:ys.max()+4, x0:xs.max()+4]; near = cv2.dilate(ink[S].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0; a = (ink[S] if alpha is None else alpha[S]*near).astype(np.float32); K = 4 if ys.max()-ys.min() < 400 else 2
    a = cv2.resize(a, None, fx=K, fy=K, interpolation=cv2.INTER_CUBIC); z = (a > .5).astype(np.uint8); n, l, s, c = cv2.connectedComponentsWithStats(z, connectivity=8); s = s[1:]; s = s[s[:, 4] > 8*K]
    if not len(s): return None
    H = s[:, 3]/K; big = H > .45*np.percentile(H, 90); h, w, cy = H[big], s[big, 2]/K, (s[big, 1]+s[big, 3]/2)/K; lower = np.percentile(h, 90)/np.median(h) > 1.22; cap = float(np.percentile(h, 88) if lower else np.median(h))
    o = np.sort(cy); cut = np.where(np.diff(o) > .55*cap)[0]; rows = [r.mean() for r in np.split(o, cut+1)]; one = np.where(cy < (o[cut[0]]+.01 if len(cut) else 1e9))[0]; one = one[np.argmin(s[big, 0][one])]; d = np.diff(rows); dt = cv2.distanceTransform(np.pad(z, 1), cv2.DIST_L2, 5); rd = dt[(dt == cv2.dilate(dt, np.ones((3, 3)))) & (dt > .5*K)]; ok = w < 1.6*h; cur = _tilt_curve(a)
    return dict(cap=cap, xh=float(np.median(h)), lead=float(np.median(d)) if len(d) else None, rows=len(rows), stroke=float(2*np.median(rd)/K) if len(rd) else 1., curve=cur, tilt=_tilt(cur) if cur.any() else 0., wide=float(np.median(w[ok]/h[ok])) if ok.any() else .8, lower=bool(lower), n=len(h), hs=h, first=float(h[one]/np.median(h)), body=h[np.setdiff1d(np.arange(len(h)), (lambda q: q[np.argsort(s[big, 0][q])][-2:])(np.where(cy > (o[cut[-1]]+.01 if len(cut) else -1e9))[0]))])

def small_letters(A):
    """Высота заглавной, если реплики набраны строчными, иначе None. Признаки: реплики начинаются с буквы выше остальных
    или высоты по всей странице - два плотных пика, 1 и 1,35-1,5 (у заглавных пик один, у рукописных он размазан)."""
    B = [m for m in A if m['n'] >= 5]; F = [m['first']*np.median(m['hs']) for m in B if 1.24 < m['first'] < 1.7]; head = len(F) > 1 and len(F) >= .6*len(B)
    H = [m['hs']/np.median(m['hs']) for m in A if m['n'] >= 6]; h = np.concatenate(H) if H else np.zeros(0); u = (h > 1.28) & (h < 1.7); lo = h[h < 1.28]
    peaks = u.sum() >= 3 and .06 < u.mean() < .5 and h[u].mean() > 1.36 and h[u].std() < .07 and lo.std() < .075 and ((h > 1.22) & (h < 1.3)).mean() < .04
    # заглавных и высоких строчных (l, h, b, k) больше половины: медиана попала на них, а строчные ниже - плотный пик около 0,7. Хвост реплики (!, ?) не считается
    G_ = [m['body']/np.median(m['hs']) for m in A if m['n'] >= 5 and len(m['body']) >= 3]; h2 = np.concatenate(G_) if G_ else np.zeros(0); d = (h2 > .6) & (h2 < .8); t = h2[h2 >= .8]
    if not head and not peaks and d.sum() >= 4 and .2 < d.mean() < .55 and h2[d].std() < .06 and t.std() < .06 and np.mean([((q > .6) & (q < .8)).any() for q in G_]) > .6: return float(np.median(np.concatenate([m['hs'][m['hs'] >= .8*np.median(m['hs'])] for m in A])))
    return float(np.median(F)) if head else float(np.median(h[u])*np.median(np.concatenate([m['hs'] for m in A]))) if peaks else None

def two_heights(A):
    """(строчная, заглавная), если буквы реплик лежат в двух плотных кучках высоты и обе есть в большинстве реплик, иначе None."""
    B = [m['hs'] for m in A if m['n'] >= 6]; h = np.sort(np.concatenate(B)) if B else np.zeros(0)
    if len(h) < 20: return None
    i = 1+int(np.argmax(np.diff(h)/h[:-1])); lo, hi = h[:i], h[i:]; a, b = np.median(lo), np.median(hi); both = [(np.abs(q/a-1) < .13).any() and (np.abs(q/b-1) < .13).any() for q in B]
    return (float(a), float(b)) if .62 < a/b < .8 and min(len(lo), len(hi)) >= .25*len(h) and lo.std() < .07*a and hi.std() < .07*b and np.mean(both) > .7 else None

def _alpha(im, bg, col):
    v = np.array(col, float)-np.array(bg, float); return np.clip(((im-np.array(bg, float))*v).sum(2)/max(1, (v*v).sum()), 0, 1).astype(np.float32)

# ---------- клин бабла по одной точке ----------
def balloon(im, seed, tol=26, limit=None):
    """Bubble по точке. Неровный фон (градиент, фактура) - заливка по плавным переходам."""
    try: B = U.find(im, seed, tol, limit)
    except (ValueError, IndexError, np.linalg.LinAlgError):                      # сбой на одном бабле не роняет страницу: пишем в квадрат вокруг точки
        H, W = im.shape[:2]; x, y = map(int, seed); m = np.zeros((H, W), bool); m[max(0, y-50):y+50, max(0, x-80):x+80] = True; z = np.zeros((H, W), bool); return U.Bubble(mask=m, full=m, center=(x, y), ink=z, bg=U._bg(im, seed)[0], cut=False, leak=False, box=None, rect=True, wall=z, seed=(x, y), edge=False)
    if B.box is not None and not B.edge: return B
    if B.box is None:                                                           # точка попала неудачно (рамка, толстая буква): поискать рядом
        for dx, dy in ((14, 0), (-14, 0), (0, 12), (0, -12), (28, 0), (-28, 0), (0, 24), (0, -24)):
            try: Q = U.find(im, (seed[0]+dx, seed[1]+dy), tol, limit)
            except (ValueError, IndexError, np.linalg.LinAlgError): continue
            if Q.box is not None and not Q.edge and Q.box[0]-25 < seed[0] < Q.box[2]+25 and Q.box[1]-20 < seed[1] < Q.box[3]+20: return Q
    x, y = map(int, seed); H, W = im.shape[:2]; z = cv2.GaussianBlur(im, (3, 3), 0); sd = B.seed
    if B.box is None:                                                          # фактурная плашка: ровного цвета у точки нет, и поиск ушёл на белое поле. Берётся самый частый приблизительный цвет рядом
        q = np.s_[max(0, y-16):y+17, max(0, x-16):x+17]; r = z[q].astype(int); u, i, n = np.unique((r//32).reshape(-1, 3), axis=0, return_inverse=True, return_counts=True); g = i.reshape(r.shape[:2]) == n.argmax(); c = np.median(r[g], 0); e = cv2.morphologyEx(z[q], cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8)).max(2); a, b = np.where((np.abs(r-c).max(2) < 14) & (e < 16))      # не край буквы
        if len(a) and np.abs(c-B.bg).max() > 30: j = ((a+q[0].start-y)**2+(b+q[1].start-x)**2).argmin(); sd = (int(b[j]+q[1].start), int(a[j]+q[0].start))
    for t in (2, 3, 5):
        m = np.zeros((H+2, W+2), np.uint8); cv2.floodFill(z.copy(), m, sd, 0, (t,)*3, (t,)*3, 4 | (1 << 8) | cv2.FLOODFILL_MASK_ONLY); m = m[1:-1, 1:-1] > 0
        n, l, s, _ = cv2.connectedComponentsWithStats((~m).astype(np.uint8), connectivity=8); f = m | np.isin(l, [i for i in range(1, n) if s[i, 2] < 160 and s[i, 3] < 95 and s[i, 0] > 0 and s[i, 1] > 0 and s[i, 0]+s[i, 2] < W and s[i, 1]+s[i, 3] < H])
        if f.mean() > .12 or f.sum() < 400: continue
        f = U._core(f, seed); u = cv2.dilate((f & ~m).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0; c = im.copy(); T.fill_smooth(c, u & f, u) if (u & f).any() else None; ink = f & ~m & (np.abs(im.astype(int)-c).max(2) > 40)
        if ink.sum() < max(25, 1.25*B.ink.sum()): continue
        ys, xs = np.where(ink); return U.Bubble(mask=f, full=f, center=tuple(map(float, U._middle(f))), ink=ink, bg=np.median(c[ink], 0), cut=False, leak=False, box=(xs.min(), ys.min(), xs.max()+1, ys.max()+1), rect=False, wall=np.zeros((H, W), bool), seed=sd, edge=False)
    return B

def _only_letters(ink):
    """Для замера: куски самой частой высоты и до полутора выше. Штрихи рамки, точки и каракули размер не портят."""
    n, l, s, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8); h = s[1:, 3].astype(float); ok = (h > 5) & (s[1:, 2] < 1.8*h+3)
    if ok.sum() < 3: return ink
    v = h[ok]; c = np.array([(np.abs(v-x) <= max(1.1, .09*x)).sum() for x in v]); m = np.median(v[np.abs(v-v[c.argmax()]) <= max(1.1, .09*v[c.argmax()])]); return np.isin(l, 1+np.where(ok & (h > .78*m) & (h < 1.6*m))[0])

def _core(im, ink, bg, col):
    """Буквы без каймы сглаживания: пиксели дальше половины контраста от фона."""
    v = np.array(col, float)-bg; return ink & (((im-np.array(bg, float))*v).sum(2)/max(1, (v*v).sum()) > .5)

def strokes(im, B, col):
    """Просветы и штрихи контура внутри бабла (рваный, обведённый в несколько линий): не буквы, стирать нельзя."""
    n, l, s, _ = cv2.connectedComponentsWithStats(B.ink.astype(np.uint8), connectivity=8); L = _only_letters(B.ink); keep = np.zeros(B.ink.shape, bool); ids = [i for i in np.unique(l[L]) if i]
    if n < 4 or not ids: return keep
    far = lambda i: np.percentile(np.abs(im[l == i].astype(int)-np.array(col)).max(1), 15)      # не медиана: у тонких букв почти все точки сглажены
    v = np.array([far(i) for i in ids]); ids = [i for i, q in zip(ids, v) if q < 60]
    if len(ids) < 2: return keep
    h = float(np.median(s[ids, 3])); t = np.isin(l, ids); z = cv2.dilate(t.astype(np.uint8), np.ones((int(1.3*h)*2+1, int(.9*h)*2+1), np.uint8)); _, g = cv2.connectedComponents(z); main = np.bincount(g[t]).argmax(); core = t & (g == main); C_ = {i: far(i) for i in range(1, n)}
    for _ in range(4):                                                            # многоточие, запятые: шаг за шагом от последней буквы
        d = T._dt(~core); new = [i for i in range(1, n) if C_[i] < 90 and s[i, 3] < 1.6*h and not core[l == i].any() and d[l == i].min() < .8*h]
        if not new: break
        core |= np.isin(l, new)
    near = T._dt(~core); deep = T._dt(B.full)
    for i in range(1, n):
        m = l == i
        if core[m].any() or near[m].min() < .3*h: continue
        if C_[i] > 45 or deep[m].min() < .45*h and not (.6*h < s[i, 3] < 1.6*h and s[i, 2] < 1.3*h): keep |= m
    return keep

def front(im, B):
    """Бабл вместе с белыми линиями контура, которые выходят за его край."""
    if B.box is None: return B.full
    if B.leak or B.full.sum() > 1.6*B.mask.sum(): return cv2.morphologyEx((B.mask | B.ink).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 0      # слит с полем или рамкой: сверху лежит только сам бабл, а не всё белое на странице
    y, x = np.where(B.full); H, W = B.full.shape; q = np.s_[max(0, y.min()-30):min(H, y.max()+31), max(0, x.min()-30):min(W, x.max()+31)]; same = (np.abs(im[q].astype(int)-np.array(B.bg)).max(2) < 40) | (B.full[q] & (np.abs(im[q].astype(int)-np.array(B.bg)).max(2) < 40)); _, l = cv2.connectedComponents(same.astype(np.uint8), connectivity=8); ids = np.setdiff1d(np.unique(l[B.full[q] & same]), [0]); m = np.zeros((H, W), bool); m[q] = np.isin(l, ids)
    if B.ink.any(): t = B.ink & ~strokes(im, B, _color(im, B.ink, B.bg)); m |= B.full & (cv2.dilate(t.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)      # под буквами тоже бабл, а не дырка
    return m if (m & ~B.full).sum() < .5*B.full.sum() else B.full & m

def _color(im, ink, bg):
    v = im[ink].astype(int); d = np.abs(v-bg).sum(1); return tuple(int(x) for x in np.median(v[d >= np.percentile(d, 65)], 0))

# ---------- подбор встроенного шрифта под измеренное ----------
_cal = {}
def match_hand(M):
    """вес, ширина и наклон встроенного рукописного шрифта под оригинал."""
    if 300 not in _cal:
        for w in (300, 400, 500, 600, 700, 800):
            z = np.zeros((90, 1500, 3), np.uint8); f = T._font(f'hand:{w}', 60*T.SS)[1]; a = Image.new('L', (1500*T.SS//4, 90*T.SS//4)); f = T._font(f'hand:{w}', 60*T.SS//4)[1]
            ImageDraw.Draw(a).text((10, 60*T.SS//4), 'EDWARD THINKS NOISE', font=f, fill=255, anchor='ls'); a = np.array(a); k = metrics(a > 100, a/255.); _cal[w] = (k['stroke']/k['cap'], k['wide'])
    r = M['stroke']/M['cap']; ws = sorted(k for k in _cal if isinstance(k, int)); wt = float(np.interp(r, [_cal[w][0] for w in ws], ws)); wide = float(np.clip(M['wide']/np.interp(wt, ws, [_cal[w][1] for w in ws]), .86, 1.1))
    return f"hand:{int(np.clip(wt, 320, 760))}", wide, float(np.clip(M['tilt'], -.05, .3))

def own_tilt(font):
    """Собственный наклон шрифта, чтобы не наклонить его дважды."""
    if font not in _cal: a = Image.new('L', (900, 120)); f = T._font(font, 80); cy = f.own('Н'); ImageDraw.Draw(a).text((20, 90), 'НОПИШТГЕ' if cy else 'HNMIETLF', font=f[0 if cy else 1], fill=255, anchor='ls'); a = np.array(a); _cal[font] = metrics(a > 100, a/255.)['tilt']
    return _cal[font]

# ---------- звуки ----------
def sfx_mask(im, area, color, tol=95):
    """Маска букв звука: area - бокс или многоугольник, color - цвет букв."""
    a = np.array(area, float); poly = [(a[0], a[1]), (a[2], a[1]), (a[2], a[3]), (a[0], a[3])] if a.ndim == 1 else a; z = np.zeros(im.shape[:2], np.uint8); cv2.fillPoly(z, [np.array(poly, np.int32)], 1)
    m = (np.abs(im.astype(int)-np.array(color)).max(2) < tol) & (z > 0); m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)); n, l, s, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    return np.isin(l, [i for i in range(1, n) if s[i, 4] > 2])

def lit(im, ink, color, area, tol=95):
    """Буквы с обводкой на фоне того же цвета: фон отрезан от букв обводкой и окружает рамку area, буквы внутри обводки замкнуты.
    Соседний звук, рамка кадра и буква, обрезанная краем страницы, - не фон: они занимают малую часть границы.
    Штрихи рисунка того же цвета, которые заходят в рамку area снаружи, - тоже не буквы."""
    y, x = np.where(ink)
    if not len(y): return ink
    a = np.array(area, float).reshape(-1, 2); (ax, ay), (bx, by) = a.min(0), a.max(0); p = int(max(16, .35*min(bx-ax, by-ay))); H, W = ink.shape; x0, y0, x1, y1 = max(0, int(ax)-p), max(0, int(ay)-p), min(W, int(bx)+p+1), min(H, int(by)+p+1); q = np.s_[y0:y1, x0:x1]
    same = (np.abs(im[q].astype(int)-np.array(color)).max(2) < tol).astype(np.uint8) | ink[q]; _, l = cv2.connectedComponents(same, connectivity=4); rim = np.concatenate([v for v, edge in ((l[0], y0 == 0), (l[-1], y1 == H), (l[:, 0], x0 == 0), (l[:, -1], x1 == W)) if not edge] or [l[:0, 0]]); far = [i for i, c in zip(*np.unique(rim, return_counts=True)) if i and c > .25*len(rim)]; out = ink.copy(); near = np.setdiff1d(rim, [0, *far]); mine, full = (np.bincount(v, minlength=l.max()+1) for v in (l[ink[q]], l.ravel())); far += [i for i in near if mine[i] < .06*ink.sum() and mine[i] < .5*full[i]]; out[q] &= ~np.isin(l, far)
    return out if out.sum() > .03*ink.sum() else ink                              # обводка с разрывами: буквы слились с фоном, оставить как было

def thick(ink):
    """Буквы без тонкой штриховки рисунка того же цвета: штрихи заметно тоньше основной толщины буквы убраны. Стирается по-прежнему всё, это маска для измерений."""
    d = cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, 5); rd = np.sort(d[(d == cv2.dilate(d, np.ones((3, 3)))) & (d > .5)])
    if len(rd) < 9: return ink
    c = np.cumsum(rd**2); R = float(rd[np.searchsorted(c, c[-1]/2)])
    if R < 3: return ink
    a = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN, U.EL(max(1, round(.42*R)))); n, l, s, _ = cv2.connectedComponentsWithStats(a, connectivity=8); a = np.isin(l, [i for i in range(1, n) if s[i, 4] > 3*R*R]); out = (cv2.dilate(a.astype(np.uint8), U.EL(max(1, round(.9*R)))) > 0) & ink; n, _, s, _ = cv2.connectedComponentsWithStats((ink & ~out).astype(np.uint8), connectivity=8); return out if out.sum() > .25*ink.sum() and (s[1:, 4] > 5).sum() >= 12 else ink      # штриховка - это много тонких линий

def inside(im, ink, color, ring, tol=95):
    """Буквы с обводкой: из маски уходят куски фона того же цвета - щели между буквами, середина «О», пятна у края area. Только для измерений: стирается по-прежнему всё."""
    D = np.abs(im.astype(int)-np.array(color)).max(2); firm = ink & (D < tol); n, l, s, _ = cv2.connectedComponentsWithStats(firm.astype(np.uint8), connectivity=4); big = [i for i in range(1, n) if s[i, 4] > 12]      # маска стирания шире букв и местами перекрывает тонкую обводку
    if len(big) < 2: return ink
    near = cv2.dilate((np.abs(im.astype(int)-np.array(ring)).max(2) < 90).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0      # у буквы обводка идёт по всему краю, у щели между буквами - нет
    _, f = cv2.connectedComponents((D < tol).astype(np.uint8), connectivity=4); full = np.bincount(f.ravel()); dt = cv2.distanceTransform(firm.astype(np.uint8), cv2.DIST_L2, 5); I = {}
    for i in big:
        x, y, w, h, a = s[i]; q = np.s_[y:y+h, x:x+w]; m = l[q] == i; core = m & (dt[q] >= min(2, dt[q][m].max())); r = dt[q][m & (dt[q] == cv2.dilate(dt[q], np.ones((3, 3))))]; I[i] = dict(m=m, q=q, a=int(a), off=float(np.median(D[q][core])), out=full[f[q][m][0]]-a, r=float(r.max()), b=(x, y, x+w, y+h))
        q = np.s_[max(0, y-2):y+h+2, max(0, x-2):x+w+2]; e = cv2.dilate((l[q] == i).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0; e &= l[q] != i; I[i]['ring'] = float(near[q][e].mean()) if e.any() else 0.
    clean = np.percentile(np.repeat([v['off'] for v in I.values()], [v['a'] for v in I.values()]), 15); top = np.percentile(np.repeat([v['ring'] for v in I.values()], [v['a'] for v in I.values()]), 85); keep = {i: v for i, v in I.items() if v['ring'] > (.96 if top > .995 else .85)*top and v['off'] < clean+22 and v['out'] < .5*v['a']+20}
    for i in list(keep):                                                         # середина буквы: кусок целиком в дырке другого
        for j, u in keep.items():
            v = keep[i]
            if j != i and u['b'][0] < v['b'][0] and u['b'][1] < v['b'][1] and u['b'][2] > v['b'][2] and u['b'][3] > v['b'][3]:
                fl = np.pad((~u['m']).astype(np.uint8), 1, constant_values=1); _, h = cv2.connectedComponents(fl, connectivity=4); y, x = np.argwhere(v['m'])[0]
                if h[y+v['b'][1]-u['b'][1]+1, x+v['b'][0]-u['b'][0]+1] != h[0, 0]: del keep[i]; break
    if keep: R = float(np.median([v['r'] for v in keep.values() for _ in range(max(1, int(max(v['b'][2]-v['b'][0], v['b'][3]-v['b'][1])))) ])); keep = {i: v for i, v in keep.items() if v['r'] < 1.9*R or max(v['b'][2]-v['b'][0], v['b'][3]-v['b'][1]) > 8*v['r']}      # крупная первая буква толще остальных, но вытянута, а пятно фона - нет
    out = np.isin(l, list(keep)); out = cv2.dilate(out.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ink & ((l == 0) | out); return out if out.sum() > .15*ink.sum() and len(keep) > 1 else ink

def hue(o):
    """Цвет, записанный как '#8a3f3f' или 'red', - в числа, чтобы дальше считалось одинаково."""
    c = o.get('color')
    if isinstance(c, list): a, *m = [hue(dict(color=q))['color'] for q in c]; return dict(o, color=a, _more=[NAMED.get(q, q) for q in m])      # растяжка цвета: перечислены все
    if not isinstance(c, str) or c in NAMED: return o
    try: return dict(o, color=ImageColor.getrgb(c)[:3])
    except ValueError: raise ValueError(f"color={c!r}: нужно имя цвета, '#rrggbb' или (r, g, b)") from None

def rings(o):
    """Обводка в любой записи - ('white', 4), [('black', 7), ('white', 3)], цвет числами - в кольца [((r,g,b), ширина)]."""
    if not o: return []
    try:
        o = [o] if len(o) == 2 and isinstance(o[1], (int, float)) else o
        return [(tuple(int(v) for v in (NAMED.get(c) or ImageColor.getrgb(c) if isinstance(c, str) else c))[:3], float(w)) for c, w in o]
    except (TypeError, ValueError): raise ValueError(f"outline={o!r}: нужно ('white', 4) или [('black', 7), ('white', 3)] - цвет и ширина, кольца от внешнего к внутреннему") from None

def cells(ink, orig='', tilt=0.):
    """Буквы оригинала слева направо: [(маска, бокс)]. Если известно слово orig, слитные куски режутся, лишние склеиваются."""
    n, l, s, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8); I = [i for i in range(1, n) if s[i, 4] > 1]
    if not I: return [], []
    hm = max(s[i, 3] for i in I); bb = lambda m: (lambda y, x: (int(x.min()), int(y.min()), int(x.max())+1, int(y.max())+1))(*np.where(m)); big = sorted([i for i in I if s[i, 3] >= .36*hm], key=lambda i: s[i, 0]); C = []
    for i in big:
        m = l == i; b = bb(m)
        if C:
            q = C[-1][1]; ov = min(q[2], b[2])-max(q[0], b[0]); w = min(q[2]-q[0], b[2]-b[0]); yo = min(q[3], b[3])-max(q[1], b[1])
            if ov > .6*w and (yo < .3*min(q[3]-q[1], b[3]-b[1]) or ov > .9*w): C[-1] = (C[-1][0] | m, bb(C[-1][0] | m)); continue
        C.append((m, b))
    for i in sorted([i for i in I if s[i, 3] < .36*hm], key=lambda i: s[i, 0]):              # точки и мелкие царапины
        m = l == i; b = bb(m); cx, cy = (b[0]+b[2])/2, (b[1]+b[3])/2; best = None
        for k, (_, q) in enumerate(C):
            if q[3]-q[1] < .36*hm: continue
            inside = q[0]-1 <= cx <= q[2]+1 and q[1]-2 <= cy <= q[3]-.12*(q[3]-q[1]); foot = (q[0]+q[2])/2-tilt*(q[3]-q[1])*.5; under = b[1] >= q[3]-.3*(q[3]-q[1]) and q[2]-q[0] < .62*(q[3]-q[1]) and abs(cx-foot) < .3*(q[3]-q[1]) and (orig == '' or '!' in orig or '?' in orig)
            if inside or under:
                d = abs(cx-foot) if under else 0
                if best is None or d < best[0]: best = (d, k)
        if best: k = best[1]; C[k] = (C[k][0] | m, bb(C[k][0] | m))
        elif C and C[-1][1][3]-C[-1][1][1] < .36*hm and b[0]-C[-1][1][2] < .45*hm: C[-1] = (C[-1][0] | m, bb(C[-1][0] | m))   # точки многоточия - вместе
        else: C.append((m, b))
    C.sort(key=lambda c: (c[1][0]+c[1][2])/2)
    return _fit_word(C, orig, tilt, hm, bb) if orig and len(C) != len(orig) else (C, [True]*len(C))

LATW = {'…': .55, **dict(zip('ABCDEFGHIJKLMNOPQRSTUVWXYZ!?.,-', (.8, .6, .65, .7, .55, .55, .7, .7, .16, .45, .68, .5, .92, .7, .75, .6, .8, .66, .55, .7, .7, .75, 1.05, .72, .7, .65, .28, .5, .14, .14, .4)))}
def _fit_word(C, orig, tilt, hm, bb):
    """Сопоставить куски и буквы слова: слитные куски режутся, распавшиеся буквы склеиваются."""
    n, m = len(C), len(orig); small = [q[3]-q[1] < .36*hm for _, q in C]; INF = 1e9; D = np.full((n+1, m+1), INF); D[0, 0] = 0; B = {}
    def want(ch, h): return LATW.get(ch, .7)*(hm if ch in '…,.-' else h)
    def cost(i, a, j, k):
        x0, y0, x1, y1 = min(q[0] for _, q in C[i:i+a]), min(q[1] for _, q in C[i:i+a]), max(q[2] for _, q in C[i:i+a]), max(q[3] for _, q in C[i:i+a]); h = y1-y0; w = x1-x0-abs(tilt)*h*.5; e = sum(want(c, h) for c in orig[j:j+k]); v = abs(w-e)/hm+(.12+.6*(not any(small[i:i+a])))*(a-1)+.18*(k-1)
        for c in orig[j:j+k]: v += 1.5*((c in '…,.-') != all(small[i:i+a]))
        return v
    for i in range(n+1):
        for j in range(m+1):
            if D[i, j] >= INF: continue
            for a, k in [(1, k) for k in range(1, 6)]+[(2, 1), (3, 1)]:
                if i+a <= n and j+k <= m:
                    v = D[i, j]+cost(i, a, j, k)
                    if v < D[i+a, j+k]: D[i+a, j+k] = v; B[i+a, j+k] = (i, j)
    if D[n, m] >= INF: return C, [True]*n
    seg = []; i, j = n, m
    while i or j: a, b = B[i, j]; seg.insert(0, (a, i, b, j)); i, j = a, b
    out, ok = [], []
    for a, i, b, j in seg:
        z = np.any([C[q][0] for q in range(a, i)], 0); q = bb(z); Y, X = np.where(z); u = X+tilt*(Y-(q[1]+q[3])/2); lo, hi = u.min(), u.max()+1; W = np.array([want(c, q[3]-q[1]) for c in orig[b:j]]); cut = [lo]
        e = np.arange(np.floor(lo), np.ceil(hi)+1); hst = np.histogram(u, e)[0].astype(float); cc = (e[:-1]+e[1:])/2
        for t in np.cumsum(W)[:-1]/W.sum():                                                   # граница - самое тонкое место рядом с ожидаемым
            g = lo+t*(hi-lo); pad = max(2., .55*W.min()); near = (np.abs(cc-g) < .14*(q[3]-q[1])+1.5) & (cc > cut[-1]+pad) & (cc < hi-pad); cut.append(cc[near][np.argmin(hst[near]+.5*np.abs(cc[near]-g))] if near.any() else g)
        cut.append(hi+1)
        for c0, c1 in zip(cut, cut[1:]):
            t = np.zeros_like(z); g = (u >= c0) & (u < c1); t[Y[g], X[g]] = True
            if t.sum() < 3: return C, [True]*n
            out.append((t, bb(t))); ok.append(j-b == 1)
    return out, ok

def tool(ink, M):
    """Инструмент художника: сухая кисть, перо, маркер, ручка."""
    big = cv2.resize(ink.astype(np.float32), None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC) > .5; cs, _ = cv2.findContours(big.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE); a = big.sum()/16
    sm = cv2.GaussianBlur(big.astype(np.float32), (0, 0), 1.1*M['stroke']) > .5; L = lambda z: sum(cv2.arcLength(q, True) for q in cv2.findContours(z.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]) or 1; lost = float((big ^ sm).sum()/max(1, big.sum())); fat = M['stroke']/M['cap']
    if fat > .105: k = 'brush' if lost > .16 else 'marker'
    else: k = 'ink' if lost > .3 else ('marker' if fat > .085 else 'pen')
    return k, dict(fat=round(fat, 3), rough=round(lost, 3))

def auto_boxes(text, C, lo=None, hi=None, small=.4):
    """Разложить русские буквы по дорожке оригинала: та же линия, те же размеры и их изменение к концу слова."""
    L = [b for _, b in C if b[3]-b[1] > small*max(q[3]-q[1] for _, q in C)] or [b for _, b in C]; x0, x1 = min(b[0] for b in L), max(b[2] for b in L); x0 = max(x0, lo) if lo is not None else x0; x1 = min(x1, hi) if hi is not None else x1; cx = [(b[0]+b[2])/2 for b in L]; cy = [(b[1]+b[3])/2 for b in L]; h = [b[3]-b[1] for b in L]; md = np.median(h); h = [max(q, .66*md) for q in h]
    if len(h) > 2: t = np.arange(len(h)); ln = lambda v: [v[0]]+[.4*a+.6*b for a, b in zip(v[1:], np.polyval(np.polyfit(t[1:], v[1:], 1), t[1:]))]; h, cy = ln(h), ln(cy)
    w = np.array([.3 if c == ' ' else T.wide(c)*(1. if c not in '!.,?' else .8)+.12 for c in text]); hw = np.interp(np.cumsum(w)-w/2, np.linspace(0, w.sum(), len(h)), h) if len(h) > 1 else np.full(len(w), h[0]); w = w*hw; e = np.r_[0, np.cumsum(w)]/w.sum()*(x1-x0)+x0; out = []
    for i, c in enumerate(text):
        X = (e[i]+e[i+1])/2; H = np.interp(X, cx, h); Y = np.interp(X, cx, cy); g = .06*(e[i+1]-e[i]); out.append((e[i]+g, Y-H/2, e[i+1]-g, Y+H/2))
    return out

def align(orig, text, C):
    """Пары (номер русской буквы, номер клетки оригинала) для одинаковых на вид букв, в порядке слова."""
    b = text; a = [c if c in b else SAME.get(c, '') for c in orig.upper()]; n, m = len(a), len(b); D = np.zeros((n+1, m+1)); v = lambda i, j: 1-.02*abs(i-j)/max(n, m)      # из двух одинаковых букв берётся та, что стоит ближе
    for i in range(n-1, -1, -1):
        for j in range(m-1, -1, -1): D[i, j] = max(D[i+1, j], D[i, j+1], (v(i, j)+D[i+1, j+1]) if a[i] == b[j] else 0)
    i = j = 0; P = []
    while i < n and j < m:
        if a[i] == b[j] and D[i, j] == v(i, j)+D[i+1, j+1]: P.append((j, i)); i += 1; j += 1
        elif D[i+1, j] >= D[i, j+1]: i += 1
        else: j += 1
    return P

def roomy(P, n, m):
    """Из совпавших букв оставить на месте те, между которыми новым буквам не тесно и не пусто. Остальные рисуются по-новому. P - пары align, n и m - букв в новом слове и в оригинале."""
    best = []
    for k in range(2**len(P)-1, 0, -1):
        Q = [p for i, p in enumerate(P) if k >> i & 1]; e = [(-1, -1), *Q, (n, m)]; g = [(b[0]-a[0]-1, b[1]-a[1]-1) for a, b in zip(e, e[1:])]
        if len(Q) > len(best) and all(a == b == 0 or a and b and .66 <= a/b <= 1.5 for a, b in g): best = Q
    return best or [p for p in P[-1:] if p == (n-1, m-1)]

class Page:
    def __init__(self, src, noise=3, scale=None):
        self.src, self.meta = T.load(src); self.log = []; self.k = 1
        if noise is not None:
            import enhance as E
            try:
                a, self.k = E.enhance(self.src, noise, scale); part, loss = E.tone_loss(self.src, a, self.k); self.log.append(f'waifu2x: шум {noise}, масштаб x{self.k}, {a.shape[1]}x{a.shape[0]}' + (f'. РАСТР СГЛАДИЛСЯ на {loss:.0%}: повтори с noise=1' if part > .02 and loss > .25 else '')); self.src = a
            except Exception as e: self.log.append(f'waifu2x не сработал ({e}): страница обработана без улучшения')
        self.clean = self.src.copy(); self.bank = {}; self.view = []; self.top = []; self.draw = False; self.keen = {}; self.cutn = 0; self.look = []; self.balloons = []
    def note(self, *a): self.log.append(' '.join(map(str, a)))

    # --- реплики
    def texts(self, items, **page):
        R = []
        for it in items:
            t, sd, o = (*it, {}) if len(it) == 2 else it; o = {**page, **o}
            if o.get('erase'): x0, y0, x1, y1 = map(int, o['erase']); self.src[y0:y1, x0:x1] = U._bg(self.src, sd)[0]; self.clean[y0:y1, x0:x1] = self.src[y0:y1, x0:x1]
            B = balloon(self.src, sd, o.get('tol', 26), o.get('limit')); ink = B.ink; bg = B.bg; M = None; col = (12,)*3 if bg.mean() > 110 else (255,)*3
            if ink.any():
                col = _color(self.src, ink, bg); hold = strokes(self.src, B, col); ink = ink & ~hold; B.mask = B.mask & ~hold if hold.any() else B.mask; M = metrics(_only_letters(ink), _alpha(self.src, bg, col)); M['all'] = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)[2][1:, 3].astype(float) if M else 0; k = cv2.dilate(ink.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0; k &= B.full | ink; k &= ~(cv2.dilate(hold.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0); flat = np.abs(self.src[B.mask & ~k].astype(int)-bg).max(1); q = np.percentile(flat, 95) if len(flat) else 0
                if q < 7: self.clean[k] = bg
                else: T.fill_smooth(self.clean, k)
            else: self.note(f'«{t[:20]}»: букв в этом месте не нашлось - проверь точку')
            if M and M['n'] < 3 and sum(c.isalpha() for c in t) >= 8: self.note(f'ТОЧКА МИМО БАБЛА? «{t[:20]}»: в этом месте почти нет букв оригинала, проверь координаты')
            if o.get('center'): B.center = tuple(o['center'])
            R.append((t, B, o, M, col))
        self._rest(R)
        U.divide([r[1] for r in R if not r[2].get('center')])
        A = [r[3] for r in R if r[3]] or [dict(cap=12, xh=12, rows=1, lead=20, stroke=1.7, wide=.8, curve=np.zeros(len(KS)), tilt=0., lower=False, n=1, hs=np.array([12.]), body=np.zeros(0))]; N = sum(m['n'] for m in A)
        f = lambda k, v: float(np.average([m[k] for m in v], weights=[m['n'] for m in v])); H = np.concatenate([m['hs'] for m in A]); xh = float(np.median(H)); up = H[(H > 1.17*xh) & (H < 1.9*xh)]
        big = [m for m in A if m['n'] >= 8]; two = lambda m: (lambda t: len(t) > 1 and .1 < len(t)/len(m['hs']) < .5 and np.std(t) < .1*np.mean(t))(m['hs'][m['hs'] > 1.17*np.median(m['hs'])])
        low = N >= 25 and len(big) > 0 and len(up) > 0 and np.mean([two(m) for m in big]) > .6                # строчные: в большинстве баблов буквы двух высот. По умолчанию - заглавные
        sm = small_letters(A); pq = None if low or sm else two_heights(A)
        if pq:                                                                   # букв на странице мало, но высоты ровно две: строчная и заглавная. Медиана реплики могла попасть на любую
            xh, sm = pq
            for m in A:
                a, b = (m['hs'][np.abs(m['hs']/v-1) < .13] for v in pq)
                if len(a) and len(a)+len(b) > .6*len(m['hs']): m['xh'], m['cap'] = float(np.median(a)), float(np.median(b)) if len(b) else m['cap']
        low = low or sm is not None
        cap = sm or (float(np.median(up)) if low else xh); tall = lambda m: max(m['cap'], m['xh']*cap/xh if m['n'] >= 6 else cap) if low and m['xh'] < 1.2*xh else m['cap']      # в коротком бабле заглавной может не быть: её высота - от строчных
        wm = [m for m in A if m['lead'] and m['rows'] > 1]; lead = float(np.clip(np.median([m['lead'] for m in wm])/cap, 1.4, 1.85)) if wm else 1.62
        base = [r[3] for r in R if r[3] and not re.search('[*~#]', r[0])]; base = base if sum(m['n'] for m in base) >= 14 else [r[3] for r in R if r[3] and not re.fullmatch(r'\s*([*~#]).*\1\s*', r[0])] or A; up_ = [m for m in base if m['tilt'] < .12]; base = up_ if sum(m['n'] for m in up_) > 14 else base; med = lambda k: float(np.median([k(m) for m in base for _ in range(max(1, m['n']))])); thin = med(lambda m: m['stroke']/tall(m)); g = dict(cap=cap, stroke=thin*cap, wide=f('wide', base), tilt=med(lambda m: m['tilt']))      # обычный шрифт меряем по баблам без пометок
        hand, wide, tilt = match_hand(g); hand = G.font(T.LANG, float(hand.split(':')[1])); I = []; self.fonts = {}
        for t, B, o, M, col in R:
            t = G.norm(t, T.LANG); nm = o.get('font', 'auto'); auto = nm == 'auto'; nm = hand if auto else nm; own = nm.startswith('hand'); w = o.get('wide', wide if auto and own else 1.); sl = o.get('slant', 0. if G.upright(T.LANG) else tilt if auto and own else (lambda d: d if abs(d) > .08 else 0)(g['tilt']-own_tilt(nm))); vert = bool(o.get('vertical')) and T.LANG in G.CJK; F = self.fonts.setdefault((nm, w, sl, vert), U.Font(nm, w, sl, vert)); B = U.turn(B) if vert else B; mine = M and M['n'] >= 14 and two(M); eff = (M['cap'] if mine or low else M['xh']) if M else cap; caps = o.get('caps', not (low or mine))
            if auto and M and M['n'] > 3 and not re.search('[*~#]', t) and g['tilt'] < .09:      # пометок нет: наклон и жирность всей реплики видны по оригиналу
                fat = M['stroke']/tall(M)/thin; rest = [m['tilt'] for m in A if m is not M and m['n'] >= 8]; even = low and len(rest) > 1 and np.ptp(rest) < .04      # печатный шрифт: остальные баблы стоят ровно, виден и слабый наклон
                if M['tilt'] > (.08 if even else .2): t = f'*{t}*' if fat > (1.25 if low else 1.05) else f'~{t}~'
                elif fat > 1.25: t = f'#{t}#'
            z = (M['xh']/xh if low else eff/cap) if M and M['n'] > 4 else M['xh']/cap if M and (low or not re.search(r'\w', t)) and M['xh'] > 1.35*cap and (M['n'] > 2 or M['n'] == 2 and M['hs'].min() > .8*M['hs'].max()) else 1.; z = 1. if M and z > 1.18 and re.search(r'[*~#]', t) and not re.fullmatch(r'\s*([*~#])[^*~#]*\1\s*', t) and (np.abs(M['all']/cap-1) < .15).sum()+(np.abs(M['all']/xh-1) < .15).sum() > 4 else z; z = F.k*(o['cap']/cap if o.get('cap') else z if not .82 < z < 1.18 else 1.)                # крик и шёпот: реплика заметно крупнее или мельче остальных
            q = B.ink & B.mask; gap = float(T._dt(B.mask & ~B.wall)[q].min()) if q.any() else None; I.append(((G.upper(t, T.LANG) if caps else t), U.prepare(B, cap*z, o.get('air', 1.15), gap), F, z))
        self.R, self.I, self.cap, self.lead = R, I, cap, lead; self.style = f'шрифт {hand}, буквы {cap:.1f}px, шаг {lead*cap:.0f}, ширина {wide:.2f}, наклон {tilt:.2f}, ' + ('строчные' if low else 'заглавные'); return self

    def _rest(self, R):
        """Строки оригинала, которые не попали в найденный блок, но стоят в том же бабле, и буквы, вылезшие за его край: тоже стереть. Чужие реплики не трогаются."""
        mine = np.zeros(self.src.shape[:2], np.uint8)
        for r in R: mine |= r[1].ink.astype(np.uint8)
        mine = cv2.dilate(mine, np.ones((5, 5), np.uint8)) > 0; H, W = mine.shape
        for t, B, o, M, col in R:
            if not M or M['n'] < 3 or B.box is None: continue
            y, x = np.where(B.mask); h = max(M['cap'], M['xh']); p = int(2*h)+4; q = np.s_[max(0, y.min()-p):y.max()+p+1, max(0, x.min()-p):x.max()+p+1]; im = self.src[q].astype(int); C = np.abs(im-np.array(col)).max(2) < 90; own = B.ink[q]; d = C & (np.abs(im-B.bg).max(2) > 45); n, l, s, _ = cv2.connectedComponentsWithStats((d | own).astype(np.uint8), connectivity=8); hug = cv2.morphologyEx(np.pad(B.mask[q], 30).astype(np.uint8), cv2.MORPH_CLOSE, U.EL(max(3, int(.8*h))))[30:-30, 30:-30] > 0; w = T._dt(own)[own].max(); near = np.bincount(l[mine[q]], minlength=n); Z = []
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
            if new: self.note(f'«{t[:20]}»: в этом же бабле был ещё текст ({len(new)} букв), стёрт. Проверь, что перевод его включает; если это другая реплика - дай ей свою точку')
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
                if art: T.fill_auto(self.clean, k); self.note(f'«{t[:20]}»: буквы оригинала выходят за край бабла ({len(out)}), стёрты с рисунка')
                else: self.clean[k] = B.bg
            B.ink = B.ink | f | u; mine |= cv2.dilate((f | u).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0

    def _set(self, im):
        n0 = len(self.view); S, k = U.fit_page(self.I, self.cap, self.lead); self.note(f'реплики x{len(S)}: {self.style}; общий размер {k:.0%}, неполных баблов {sum(r[1].cut for r in self.R)}')
        for r, (t, B, F, z), (t0, _, o, M, col) in zip(S, self.I, self.R):
            U.draw(im, r, F, NAMED.get(o.get('color', col), o.get('color', col)), o.get('outline') or ()); s = ' / '.join(U.plain(w) for w in r['lines'])
            if not r['ok']: self.note(f"ТЕСНО: {s}  (зазор {r['gap']:.0f}px, нужно {B.need:.0f})")
            elif r['cap'] < .9*k*self.cap*z: self.note(f"мельче остальных ({r['cap']/self.cap/z:.0%}): {s}")
            y, x = np.where(getattr(B, 'src', B).mask); self.view.append((x.min()-6, y.min()-6, x.max()+7, y.max()+7)); r['ok'] and r['cap'] >= .9*k*self.cap*z or self.look.append(self.view[-1])
        self.balloons = self.view[n0:]

    # --- звуки
    def _sfx(self, o):
        """Буквы звука на рисунке и всё, что под ними стереть: сами буквы, обводка, цветная кайма."""
        col = NAMED.get(o.get('color', 'white'), o.get('color', 'white')); ink = np.any([sfx_mask(self.src, o['area'], c, o.get('tol', 95)) for c in (col, *o.get('_more', ()))], 0); ink = ink | o['_tail'] if '_tail' in o else ink; ink = o['_in'] if '_in' in o else self._own(o, ink, col) if o.get('_type') and o.get('outline') else lit(self.src, ink, col, o['area'], o.get('tol', 95)) if o.get('outline') else ink; g = o.get('grow', 2+int(math.ceil(sum(q[1] for q in o.get('outline', []))))); k = cv2.dilate(ink.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*g+1,)*2)) > 0; v = np.array(col, float)-np.mean(col)
        if np.abs(v).max() > 60:                                                  # цветные буквы: убрать и кайму того же оттенка
            q = self.src.astype(np.float32); fr = ((q-q.mean(2, keepdims=True))*v.astype(np.float32)).sum(2)/float((v*v).sum()) > .22; k |= cv2.dilate((fr & (cv2.dilate(ink.astype(np.uint8), U.EL(9)) > 0)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        if o.get('outline') and 'grow' not in o:                                  # настоящая ширина обводки: до какого расстояния от букв вокруг в основном её цвет
            R_ = [np.array(c) for c, _ in rings(o['outline'])]; let = ink if '_in' in o else inside(self.src, ink, col, R_[-1]); y, x = np.where(let); q = np.s_[max(0, y.min()-30):y.max()+31, max(0, x.min()-30):x.max()+31]; d = cv2.distanceTransform((~let[q]).astype(np.uint8), cv2.DIST_L2, 5); dark = np.min([np.abs(self.src[q].astype(int)-c).max(2) for c in R_], 0); said = sum(w for _, w in o['outline']); real = 0; far = dark[(d > 3*said+6) & (d < 3*said+18)]; tol = min(110, max(30, .6*np.percentile(far, 25))) if len(far) > 50 else 110      # рисунок вокруг близок к цвету обводки: различать строже
            for r in range(1, int(3*said)+6):
                m = (d > r-.5) & (d <= r+.5) & ~ink[q]
                if m.sum() < 20 or r > 2 and (dark[m] < tol).mean() < .55: break
                real = r
            if real: z = np.zeros(k.shape, bool); z[q] = (d <= real+6) & (dark < min(75, tol)); z = cv2.dilate(z.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0; z[q] &= d <= real+7; k |= z      # острые углы обводки торчат дальше её ширины
            if real > said+1: k |= cv2.dilate(let.astype(np.uint8), U.EL(real+3)) > 0; self.note(f"«{o['text']}»: обводка в оригинале около {real}px, указано {said:.0f}") if real > 1.4*said else None
        if o.get('outline'):                                                      # обводка оригинала шире заявленной: стереть остатки, но не светлый рисунок, который тянется дальше
            b = cv2.dilate(ink.astype(np.uint8), U.EL(g+5)) > 0; ring = (np.abs(self.src.astype(int)-np.array(o['outline'][0][0])).max(2) < 130) & ~k; _, l = cv2.connectedComponents(ring.astype(np.uint8), connectivity=8); near = cv2.dilate(k.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0; k |= cv2.dilate(np.isin(l, np.setdiff1d(np.unique(l[ring & near]), np.append(np.unique(l[ring & ~b]), 0))).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        for q in o.get('wipe', ()):                                                # лишнее рядом: тень, сдвиг краски, обрывки
            z = np.zeros(k.shape, np.uint8); q = np.array(q, float); q = np.array([(q[0], q[1]), (q[2], q[1]), (q[2], q[3]), (q[0], q[3])]) if q.ndim == 1 else q; cv2.fillPoly(z, [q.astype(np.int32)], 1); k = k | (z > 0)
        return ink, k

    def _own(self, o, ink, col):
        """Буквы с обводкой без рисунка того же цвета вокруг: он не стирается и не мешает измерять."""
        a = lit(self.src, ink, col, o['area'], o.get('tol', 95)); let = inside(self.src, a, col, NAMED.get(o['outline'][-1][0], o['outline'][-1][0])); core = thick(let)
        if core.sum() > .75*a.sum() or core.sum() < .15*a.sum(): return a
        near = cv2.dilate(core.astype(np.uint8), U.EL(max(3, round(.6*F_.wide(core))))) > 0; n, l, s, _ = cv2.connectedComponentsWithStats((let & ~near).astype(np.uint8), connectivity=8)      # к сердцевине - её тонкие хвосты, но не штриховка
        return let & near | np.isin(l, [i for i in range(1, n) if s[i, 4] < .06*core.sum() and (cv2.dilate((l == i).astype(np.uint8), np.ones((3, 3), np.uint8))[near] > 0).any()])

    def _tails(self, o):
        """Рамка прошла по буквам: отрезанные хвосты (мелкие, того же цвета, вплотную к буквам) - тоже буквы."""
        col = NAMED.get(o.get('color', 'white'), o.get('color', 'white')); ink = sfx_mask(self.src, o['area'], col, o.get('tol', 95))
        if not ink.any(): return o
        n, l, s, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8); h = float(np.percentile(s[1:, 3], 80)); y, x = np.where(ink); p = int(h)+4; y0, x0 = max(0, y.min()-p), max(0, x.min()-p); q = np.s_[y0:y.max()+p+1, x0:x.max()+p+1]
        same = (np.abs(self.src[q].astype(int)-np.array(col)).max(2) < o.get('tol', 95)).astype(np.uint8); out = (same > 0) & ~ink[q]; n, l, s, _ = cv2.connectedComponentsWithStats(out.astype(np.uint8), connectivity=8); near = cv2.dilate(ink[q].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        ids = [i for i in np.setdiff1d(np.unique(l[near]), [0]) if s[i, 4] > 2]
        ids = [i for i in ids if s[i, 3] <= .65*h and s[i, 2] <= .9*h and s[i, 0] > 0 and s[i, 1] > 0 and s[i, 0]+s[i, 2] < l.shape[1] and s[i, 1]+s[i, 3] < l.shape[0]]      # крупное - рисунок или контур, его буква только касается
        if not ids: return o
        m = np.zeros(ink.shape, bool); m[q] = np.isin(l, ids); self.cutn += 1; return {**o, '_tail': m}

    def _sharp(self, o, col):
        """Рваные, острые буквы или ровные: решают вместе все звуки этого цвета, чтобы шрифт на странице был один."""
        k = tuple(np.array(col)//40)
        if k not in self.keen:
            V = []
            for q, c, ink, *_ in self.S:
                if not q.get('_type') or tuple(np.array(c)//40) != k or not ink.any(): continue
                _, l, s, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8); W = [(l == i, (int(s[i, 0]), int(s[i, 1]), int(s[i, 0]+s[i, 2]), int(s[i, 1]+s[i, 3]))) for i in np.argsort(-s[1:, 4])[:6]+1 if s[i, 4] > 12]; w = F_.wide(ink); V.append((K_.rough(W, ink.astype(np.float32), w), ink.sum()))
            self.keen[k] = bool(V) and float(np.average([v for v, _ in V], weights=[a for _, a in V])) > .1
        return self.keen[k]

    def _rings(self, items):
        """Звуки шрифтом, у которых обводка не указана: найти её на странице. Одна на все звуки того же цвета, ширина - по толщине букв."""
        V = {}
        for i, o in enumerate(items):
            if not o['_type'] or 'outline' in o or 'at' in o: continue
            col = NAMED.get(o.get('color', 'white'), o.get('color', 'white')); h = F_.halo(self.src, sfx_mask(self.src, o['area'], col, o.get('tol', 95)), o['area'])
            if h: items[i] = dict(o, outline=[(h[0], h[1])], _in=h[2]); continue
            ink = np.any([sfx_mask(self.src, o['area'], c, o.get('tol', 95)) for c in (col, *o.get('_more', ()))], 0) | o.get('_tail', False)
            if ink.any():
                w = F_.edge(self.src, ink, col)
                if np.ptp(col) < 30 and not o.get('_more'):                           # чёрные или белые буквы среди такого же рисунка: взять только те, что обведены противоположным цветом
                    let = thick(inside(self.src, ink, col, (255, 255, 255) if np.mean(col) < 128 else (0, 0, 0))); e = F_.edge(self.src, let, col) if let.sum() < .8*ink.sum() else []; w, ink = (e, let) if e else (w, ink)
                V.setdefault(tuple(np.array(col)//40), []).append((i, w, F_.wide(ink), float(ink.sum())))
        for g in V.values():
            hit = [(w[0], t, a) for _, w, t, a in g if w]
            if not hit or sum(a for *_, a in hit) < .35*sum(v[3] for v in g): continue
            c = tuple(int(v) for v in np.median([w[0] for w, *_ in hit], 0)); k = float(np.clip(np.median([w[1]/t for w, t, _ in hit]), .12, .6))
            for i, w, t, _ in g: items[i] = dict(items[i], outline=[(c, float(np.clip(k*t, 1.5, 12)))])
        return items

    def _over(self, o, ink):
        """Баблы, которые в оригинале лежат поверх этого звука."""
        g = [f for full, f in self.top if (ink & full).sum() < .15*max(1, ink.sum())]; return np.any(g, 0) if g else None

    def sounds(self, items):
        self.S = []; items = [hue(o) for o in items]; items = [dict(o, _sign='/' in o['text'] or o.get('style') == 'sign' or 'style' not in o and 'at' not in o and ('font' in o or len(o['text'].split()) > 2)) for o in items]; items = [dict(o, _type=not o['_sign'] and 'style' not in o and not o.get('draw', self.draw)) for o in items]; items = self._rings([o if 'at' in o else self._tails(o) for o in items]); masks = {id(o): self._sfx(o) for o in items if 'at' not in o}
        flat = [o for o in items if 'at' not in o and o.get('inpaint', True)]; big = sum(masks[id(o)][1].sum() for o in flat) > max(30000, .04*self.src.shape[0]*self.src.shape[1]); hard = [o for o in flat if big or o.get('inpaint') is True]; hid = {id(o) for o in hard}; done = np.zeros(self.src.shape[:2], bool)
        if hard:                                                                  # сложный рисунок под многими звуками: стереть все за один проход нейросети
            for o in hard:                                                         # бледная кайма цветного мазка: не стереть - нейросеть размажет её обратно
                v = np.array(NAMED.get(o.get('color', 'white'), o.get('color', 'white')), float); v = v-v.mean()
                if np.abs(v).max() > 60: q = self.src.astype(np.float32); fr = ((q-q.mean(2, keepdims=True))*v.astype(np.float32)).sum(2)/float((v*v).sum()) > .06; masks[id(o)][1][:] |= fr & (cv2.dilate(masks[id(o)][0].astype(np.uint8), U.EL(7)) > 0)
            for o in hard: g = self._over(o, masks[id(o)][0]); done |= masks[id(o)][1] & ~g if g is not None else masks[id(o)][1]
            try: import inpaint as I; self.clean = I.fill(self.src, done); self.note(f'рисунок под звуками ({len(hard)}) дорисован нейросетью')
            except Exception as e: done[:] = False; self.note(f'нейросеть недоступна ({str(e)[:80]})')
        for n, o in enumerate(items):
            hot = id(o) in hid; o = dict(o); white = None
            if 'at' in o:
                B = balloon(self.src, o['at'], o.get('tol', 26), o.get('limit')); mask, bg, ink = B.full | B.ink, B.bg, B.ink; col = o.get('color') or _color(self.src, ink, bg); raw = ink; ink = _core(self.src, ink, bg, NAMED.get(col, col)); k = (cv2.dilate(raw.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & mask; self.clean[k] = bg
            else:
                col = NAMED.get(o.get('color', 'white'), o.get('color', 'white')); ink, k = masks[id(items[n])]; k = k.copy()
                if o['_sign']: k |= sfx_mask(self.src, o['area'], col, 150) & (cv2.dilate(ink.astype(np.uint8), U.EL(6)) > 0); k |= cv2.dilate(k.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0      # мелкие бледные буквы: стереть и слабые штрихи
                for m in masks.values():                                          # соседний звук вплотную: стирать вместе, иначе его цвет затечёт в заливку
                    if (cv2.dilate(k.astype(np.uint8), U.EL(8))[m[1]] > 0).any(): k |= m[1]
                g = self._over(o, ink); k &= ~g if g is not None else True
                k &= ~done; av = (cv2.dilate(k.astype(np.uint8), U.EL(5)) > 0) & ~k & (np.abs(self.src.astype(int)-np.array(col)).max(2) < 110); err, used = T.fill_auto(self.clean, k, avoid=av if av.sum() < .6*k.sum() else None) if k.sum() > 20 and not (hot and done.any()) else (0, {})
                if hot and done.any(): pass
                elif err > 8 and o.get('inpaint', True) or o.get('inpaint') is True:
                    try: import inpaint as I; b = self.clean.copy(); b[k] = self.src[k]; self.clean[k] = I.fill(b, k)[k]; self.note(f"«{o['text']}»: рисунок под звуком дорисован нейросетью")
                    except Exception as e: self.note(f"СЛОЖНЫЙ ФОН под «{o['text']}» (ошибка {err:.0f}), нейросеть недоступна ({str(e)[:80]}): посмотри на листе, при необходимости references/handwork.md")
            col = NAMED.get(col, col)
            if o['_sign']: self.S.append((o, col, ink, None, None)); continue      # надпись в несколько строк
            if ink.any():                                                         # буквы художника срослись с чем-то того же цвета (контур бабла, рамка)
                y, x = np.where(ink); q = np.s_[max(0, y.min()-40):y.max()+41, max(0, x.min()-40):x.max()+41]; same = (np.abs(self.src[q].astype(int)-np.array(col)).max(2) < 110).astype(np.uint8); _, l = cv2.connectedComponents(same); near = cv2.dilate(ink[q].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0; t = np.isin(l, np.setdiff1d(np.unique(l[near]), [0])) & ~near
                if not o['_type'] and t.sum() > 1.5*ink.sum(): self.note(f"«{o['text']}»: в оригинале звук стоит вплотную к контуру или рисунку. Касание в результате - норма, не чинить")
            if o.get('outline') and '_in' not in o: ink = thick(inside(self.src, ink, col, NAMED.get(o['outline'][-1][0], o['outline'][-1][0])))
            if o['_type']: self.S.append((o, col, ink, None, None)); continue      # слово целиком шрифтом
            orig = word(o.get('orig', '')); M = metrics(ink, T._matte(self.src, self.clean, col)) or dict(cap=30, stroke=4, tilt=0, wide=.8); C, ok = cells(ink, orig, M['tilt']); self.S.append((o, col, ink, C, M))
            if orig and len(C) == len(orig):
                for ch, (m, b), good in zip(orig, C, ok):
                    if good and K_.like(m, b, ch, M['tilt'], M['stroke']): self.bank.setdefault((ch, tuple(np.array(col)//80)), []).append((m, b, M['stroke'], M['tilt'], K_._track(C)[1]))
        return self

    def fixes(self, items):
        """Исключения: одно место правится отдельно, остальная страница не меняется ни на точку."""
        for o in items:
            if callable(o): was = self.clean.copy(); o(self); self.note(f'исключение «{getattr(o, "__doc__", None) or o.__name__}»: своя функция, изменено точек {int((was != self.clean).any(2).sum())}'); continue
            a, do = o['area'], o.get('do', 'keep'); q = np.array(a, float); q = np.array([(q[0], q[1]), (q[2], q[1]), (q[2], q[3]), (q[0], q[3])]) if q.ndim == 1 else q; H, W = self.src.shape[:2]; z = np.zeros((H, W), np.uint8); cv2.fillPoly(z, [q.astype(np.int32)], 1); m = z > 0
            if do not in ('keep', 'paint', 'inpaint', 'clone'): raise ValueError(f"fix: do='{do}' нет, есть keep, paint, inpaint, clone")
            if not m.any(): self.note(f'исключение {do} {a}: место вне страницы, ничего не сделано'); continue
            if do == 'keep': new = self.src
            elif do == 'paint': new = np.full_like(self.src, NAMED.get(o.get('color', 'white'), o.get('color', 'white')))
            elif do == 'clone': dx, dy = [int(round(v)) for v in o['by']]; y, x = np.where(m); new = self.clean.copy(); new[y, x] = self.clean[np.clip(y+dy, 0, H-1), np.clip(x+dx, 0, W-1)]
            else:
                try: import inpaint as I; new = I.fill(self.clean, m)
                except Exception as e: new = self.clean.copy(); T.fill_auto(new, m); self.note(f'исключение inpaint: нейросеть недоступна ({str(e)[:80]}), залито проще')
            self.clean[m] = new[m]; x, y = q.min(0), q.max(0); self.view.append((x[0]-14, x[1]-14, y[0]+15, y[1]+15)); self.note(f"исключение {do} {tuple(int(v) for v in (*x, *y))}: {o.get('why') or 'причина не указана'}")

    def missed(self, items):
        """Необведённые звуки: пятна того же цвета и не тоньше букв, которых не коснулось стирание. Чёрный, белый и серый пропускаются: там весь рисунок."""
        gone = cv2.dilate((np.abs(self.src.astype(int)-self.clean).max(2) > 12).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0; out = []; todo = {}
        for o, col, ink, C, M in self.S:
            c = np.array(NAMED.get(col, col), float)
            if 'at' not in o and np.ptp(c) > 60: todo.setdefault(tuple(c), []).append(ink)
        for c, inks in todo.items():
            same = np.abs(self.src.astype(int)-np.array(c)).max(2) < 45; w = min(np.percentile(T._dt(i)[i], 90) for i in inks); big = min(np.percentile(cv2.connectedComponentsWithStats(i.astype(np.uint8))[2][1:, 4], 75) for i in inks); left = (same & ~gone).astype(np.uint8)
            top = max(np.percentile(T._dt(i)[i], 99) for i in inks); found = []
            r = max(1, int(.6*w)); core = cv2.morphologyEx(left, cv2.MORPH_OPEN, U.EL(r)); gap = int(max(6, 5*w)); _, l = cv2.connectedComponents(cv2.dilate(core, np.ones((gap, gap), np.uint8)))
            for i in range(1, l.max()+1):
                m = (l == i) & (core > 0)
                if m.sum() >= .8*big and T._dt(m).max() < 2.5*top: y, x = np.where(m); found.append((int(x.min()), int(y.min()), int(x.max())+1, int(y.max())+1))
            if left.sum() > 2*sum(i.sum() for i in inks): self.note(f'цвет звука {tuple(int(q) for q in c)} есть и в самом рисунке: нет ли пропущенных звуков, посмотри на общем виде внизу листа')      # рамки были бы шумом
            else: out += found
        return sorted(out, key=lambda b: -(b[2]-b[0])*(b[3]-b[1]))

    def _draw(self, im):
        used = {}
        for n, S_ in enumerate(self.S):
            g = self._over(S_[0], S_[2]); was = im.copy() if g is not None else None; self._draw_one(im, n, S_, used)
            if g is not None: im[g] = was[g]
        return im

    def tight(self, o, wide):
        """Слово шире найденных букв: либо перевод длинный, либо буквы оригинала нашлись не все."""
        if wide < 1.7: return
        n = lambda t: len(re.sub(r'\s', '', t)); t = phrase(o['text']); r = o.get('orig') or ''
        self.note(f"ДЛИННО: «{t}» длиннее места в {wide:.1f} раза, возьми слово короче" if not r or n(t) > n(r) else f"«{t}»: у оригинала видна только часть букв. На листе звук стоит верно - так и оставить; остались старые буквы - второй цвет в color или шире area")

    def _draw_one(self, im, n, S_, used):
        for o, col, ink, C, M in [S_]:
            if C is None:
                ys, xs = np.where(ink)
                if not len(ys): self.note(f"«{o['text']}»: буквы оригинала не найдены - проверь area/color"); continue
                if o['_type']:
                    A, how, wide = F_.draw(im, self.src, phrase(o['text']), ink, col, o.get('outline', ()), phrase(o.get('orig', '')), o.get('rot'), o.get('size', 1.), o.get('slant'), o.get('face'), o.get('weight'), self._sharp(o, col), '_in' in o or bool(o.get('_more')))
                    ys, xs = np.where((A > .1) | ink); self.view.append((xs.min()-8, ys.min()-8, xs.max()+9, ys.max()+9)); self.note(f"звук «{phrase(o['text'])}»: {how}"+(f", обводка {o['outline'][-1][1]:.0f}px" if o.get('outline') else '')); self.tight(o, wide); continue
                self.note(U.sign(im, o['text'], ink, T._matte(self.src, np.full_like(self.src, o['outline'][-1][0]) if o.get('outline') else self.clean, col)*(cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8))), col, **{a: o[a] for a in ('font', 'weight', 'caps', 'rot', 'size', 'outline', 'slant') if a in o})); self.view.append((xs.min()-14, ys.min()-14, xs.max()+15, ys.max()+15)); continue
            text = phrase(o['text']); orig = word(o.get('orig', '')); L = T.Lettering(self.src, np.full_like(self.src, NAMED.get(o['outline'][-1][0], o['outline'][-1][0])) if o.get('outline') else self.clean, col); fam = tuple(np.array(col)//80); kind, why = tool(ink, M); kind = o.get('style', kind); w = o.get('width', M['stroke']*(1.12 if kind in ('ink', 'marker') else 1.)); P = roomy(align(orig, text, C)[:10], len(text), len(C)) if orig and len(C) == len(orig) else []
            if not C: self.note(f'«{text}»: буквы оригинала не найдены - проверь area/color'); continue
            lib = None
            if kind in ('brush', 'ink', 'marker', 'pen', 'copy') and o.get('style', 'copy') == 'copy':      # буквы складываются из мазков художника
                n_, l_, s_, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8); W_ = [(l_ == i, (int(s_[i, 0]), int(s_[i, 1]), int(s_[i, 0]+s_[i, 2]), int(s_[i, 1]+s_[i, 3]))) for i in range(1, n_) if s_[i, 4] > max(6, .25*M['stroke']**2)] or C      # мазки берутся из цельных кусков: разрез слитных букв оставил бы обрубки
                soft = K_.rough(W_, L.m, M['stroke']) if 'style' not in o else 1.
                if soft < .085 or 'style' not in o and M['stroke'] < 3 and soft < .115: kind = 'even'; w = o.get('width', K_.pen(W_, L.m, M['stroke']))      # копировать нечего: у штриха нет ни щелей, ни острых концов, у тонкого их не видно
                else: R_, D_, w_ = K_.library(W_, L.m, M['stroke']); lib = (R_, D_) if R_ else None; w = o.get('width', w_) if lib else w; kind = 'copy' if lib else kind if kind != 'copy' else 'brush'
            DRY = dict(copy=.5, even=-1, brush=.7, ink=.5, marker=-1, pen=-1); face = None; o = dict(o)
            if kind != 'hand' and (any(G.script(c) in G.JOINED or T.ud.combining(c) for c in text) or kind in DRY and not all(c == ' ' or T.shape(c) or c in (o.get('shapes') or {}) for c in text)):      # букв этого письма нет среди рисованных
                if kind in DRY: o.setdefault('dry', DRY[kind])
                else: face = kind
                kind = 'hand'
            if kind == 'hand':                                                    # ровные рисованные буквы по линии оригинала
                U.sound(im, text, C, M, NAMED.get(col, col), face=face, outline=[(NAMED.get(c, c), q) for c, q in o.get('outline', [])], **{a: o[a] for a in ('dry', 'seed', 'weight', 'slant', 'jitter', 'size') if a in o}); ys, xs = np.where(ink); self.view.append((xs.min()-14, ys.min()-14, xs.max()+15, ys.max()+15)); self.note(f'звук «{text}»: hand, высота {M["cap"]:.0f}px'); U.sound.wide > 1.25*o.get('size', 1.) and self.note(f'ШИРЕ ОРИГИНАЛА: «{text}» в {U.sound.wide:.1f} раза, может вылезти за бабл или на рисунок - крик в бабле дай репликой в text с переносом через «/» и cap=, для звука на рисунке возьми слово короче'); continue
            if kind in ('copy', 'even') and o.get('boxes') and kind == 'even': kind = 'marker'
            if kind in ('copy', 'even') and not o.get('boxes'):
                H_ = np.median([b[3]-b[1] for _, b in C]); twins = lambda ch: [ch, *(k for k, v in SAME.items() if v == ch)]
                lean = K_._track(C)[1]
                def own(ch, h, wd):                                              # та же буква уже нарисована художником: берётся целиком
                    Q = [q for t_ in twins(ch) for q in self.bank.get((t_, fam), []) if .6 < h/(q[1][3]-q[1][1]) < 1.7 and abs(q[3]-M['tilt']) < .15 and abs(q[4]-lean) < .16 and abs(math.log(max(1, q[1][2]-q[1][0])*h/(q[1][3]-q[1][1])/max(1, wd))) < (1.2 if ch in '!?.' else .5)]
                    if not Q or not o.get('reuse', True): return None
                    q = min(Q, key=lambda q: .3*used.get(q[1], 0)+abs(math.log((q[1][3]-q[1][1])/h))+.6*(not any(q[0] is c[0] for c in C))); used[q[1]] = used.get(q[1], 0)+1; b = q[1]; a = L.m*(cv2.dilate(q[0].astype(np.uint8), np.ones((3, 3), np.uint8))) if not o.get('outline') else cv2.GaussianBlur((L.m*(cv2.erode(cv2.dilate(q[0].astype(np.uint8), np.ones((3, 3), np.uint8)), np.ones((3, 3), np.uint8)))).astype(np.float32), (0, 0), .6); return a[max(0, b[1]-1):b[3]+1, max(0, b[0]-1):b[2]+1], h/(b[3]-b[1])
                C = K_.level(C, ''.join(o.get('orig', '').split()), M['cap'])
                turn = o.get('rot', 0)
                if abs(turn) > 35 and not any(c == ' ' for c in text):            # слово повёрнуто целиком: выпрямить, разложить и повернуть обратно
                    ys, xs = np.where(ink); c0 = (float(xs.mean()), float(ys.mean())); d_ = int(math.hypot(np.ptp(xs), np.ptp(ys)))//2+60; t_ = cv2.getRotationMatrix2D(c0, turn, 1.); t_[:, 2] += [d_-c0[0], d_-c0[1]]; z_ = lambda a, m, sz: cv2.warpAffine(a.astype(np.float32), m, sz, flags=cv2.INTER_LINEAR); I2 = z_(ink, t_, (2*d_, 2*d_)) > .5; M2 = metrics(I2, z_(L.m, t_, (2*d_, 2*d_))) or M; C2, _ = cells(I2, orig, M2['tilt'])
                    if C2:
                        if lib: n_, l_, s_, _ = cv2.connectedComponentsWithStats(I2.astype(np.uint8), connectivity=8); R_, D_, w_ = K_.library([(l_ == i, (int(s_[i, 0]), int(s_[i, 1]), int(s_[i, 0]+s_[i, 2]), int(s_[i, 1]+s_[i, 3]))) for i in range(1, n_) if s_[i, 4] > 6], z_(L.m, t_, (2*d_, 2*d_)), M2['stroke']); lib = (R_, D_) if R_ else lib
                        A2, got = K_.word(I2.shape, text, C2, lib, w, M2['tilt'], None, seed=o.get('seed', 1)*17+n*7, shapes=o.get('shapes'), **{a: o[a] for a in ('size', 'slant', 'jitter') if a in o}); L.A = np.clip(z_(A2, cv2.invertAffineTransform(t_), L.A.shape[::-1]), 0, 1)
                else: C2 = None
                if not C2: L.A, got = K_.word(L.A.shape, text, C, lib, w, M['tilt'], own, seed=o.get('seed', 1)*17+n*7, shapes=o.get('shapes'), **{a: o[a] for a in ('size', 'slant', 'rot', 'jitter') if a in o})
                for c, wd in o.get('outline', []): L.apply(im, NAMED.get(c, c), halo=(NAMED.get(c, c), wd, 1.))
                L.apply(im, col); ys, xs = np.where((L.A > .1) | ink); self.view.append((xs.min()-8, ys.min()-8, xs.max()+9, ys.max()+9)); self.note(f"звук «{text}»: {'мазками оригинала' if lib else f'ровный фломастер ({soft:.2f})'}, {w:.1f}px, целиком взяты: {''.join(got) or '-'}"); K_.word.wide > 1.25*o.get('size', 1.) and self.note(f'ШИРЕ ОРИГИНАЛА: «{text}» в {K_.word.wide:.1f} раза - для звука на рисунке возьми слово короче'); continue
            box = [None]*len(text); anch = dict(P)
            i = 0
            while i < len(text):                                                  # участки между авторскими буквами
                if i in anch: box[i] = C[anch[i]][1]; i += 1; continue
                j = i
                while j < len(text) and j not in anch: j += 1
                a = anch[i-1]+1 if i else 0; b = anch[j] if j < len(text) else len(C); seg = C[a:b] or C[max(0, a-1):a+1]; box[i:j] = auto_boxes(text[i:j], seg, C[anch[i-1]][1][2]+.3*w if i else None, C[anch[j]][1][0]-.45*w+.1*abs(M['tilt'])*M['cap'] if j < len(text) else None, .2 if kind == 'copy' else .4); i = j
            if o.get('boxes'): box = o['boxes']
            y = [(b[1]+b[3])/2 for b in box]; x = [(b[0]+b[2])/2 for b in box]; line = math.degrees(math.atan2(y[-1]-y[0], x[-1]-x[0])) if len(x) > 1 else 0; tl = M['tilt']; steep = abs(line) > 14
            rot = o.get('rot', math.degrees(math.atan(tl)) if steep else 0); sl = o.get('slant', 0 if steep else tl)
            tot = []; shift = 0.
            for i, ch in enumerate(text):
                if ch == ' ': continue
                if i in anch and i and ch in '!?….' and L.A.any():
                    b0 = C[anch[i]][1]; Y, X = np.where(L.A[b0[1]:b0[3]] > .3); gp = b0[0]-(X.max() if len(X) else b0[0]); mv = min(0., .08*M['cap']+.4*w-gp) if ch != '…' else min(0., .12*M['cap']-(b0[0]-np.where(L.A[max(0, b0[1]-int(.4*M['cap'])):b0[3]+3] > .3)[1].max(initial=0)))
                    if mv < -2 and text[i-1] not in '!?': shift = round(mv)
                    a = L.m*(cv2.dilate(C[anch[i]][0].astype(np.uint8), np.ones((3, 3), np.uint8))); L.A = np.maximum(L.A, cv2.warpAffine(a.astype(np.float32), np.float32([[1, 0, shift], [0, 1, 0]]), a.shape[::-1])); continue
                src_ch = next((k for k, v in MIRROR.items() if v == ch and (k, fam) in self.bank), None)
                if i in anch: L.A = np.maximum(L.A, L.m*(cv2.dilate(C[anch[i]][0].astype(np.uint8), np.ones((3, 3), np.uint8)))); tot.append(ch); continue
                bank = [q for q in self.bank.get((src_ch, fam), []) if (q[1][2]-q[1][0])*(box[i][3]-box[i][1])/(q[1][3]-q[1][1]) < 1.5*(box[i][2]-box[i][0])+2]
                twin = [ch, *(k for k, v in SAME.items() if v == ch)]; same = not bank and [q for t_ in twin for q in self.bank.get((t_, fam), []) if .5 < (q[1][3]-q[1][1])/(box[i][3]-box[i][1]) < 2]; bank = bank or same
                if bank and o.get('reuse', True):
                    q = min(bank, key=lambda b: .3*used.get(b[1], 0)+abs(math.log((b[1][3]-b[1][1])/(box[i][3]-box[i][1])))); used[q[1]] = used.get(q[1], 0)+1; nc, lb, st, _ = cv2.connectedComponentsWithStats(q[0].astype(np.uint8), connectivity=8); own = np.isin(lb, [c for c in range(1, nc) if st[c, 4] > .15*st[1:, 4].max()]); Y, X = np.where(own); a = T._matte(self.src, self.clean, col)*(cv2.dilate(own.astype(np.uint8), np.ones((3, 3), np.uint8))); b0 = X.min(), Y.min(), X.max()+1, Y.max()+1;      # точка соседнего «!» к букве не относится
                    bw, bh = b0[2]-b0[0], b0[3]-b0[1]; k = (box[i][3]-box[i][1])/bh; cx = (box[i][0]+box[i][2])/2; ww = min(bw*k, (box[i][2]-box[i][0])*1.12)
                    T._stamp(L.A, T._lift(a, (max(0, b0[0]-1), max(0, b0[1]-1), b0[2]+1, b0[3]+1)), (cx-ww/2, box[i][1], cx+ww/2, box[i][3]), not same, 0 if same else [-3, 2, -4, 3][i % 4], 0 if same else 1.6*tl, float(np.clip((M['stroke']-q[2]*k)/2, -1.1, .6))); tot.append(ch+('' if same else '*')); continue
                if kind == 'copy':
                    L.A = np.maximum(L.A, K_.letter(L.A.shape, ch, box[i], *lib, w, slant=sl, rot=rot if np.isscalar(rot) else rot[i], seed=o.get('seed', 1)*17+n*7+i, shapes=o.get('shapes'))); continue
                if kind not in ('brush', 'ink', 'marker', 'pen'):                    # стиль = имя или путь шрифта: печатные, блочные звуки
                    f = T._font(kind, 220).pick(ch); a = Image.new('L', (420, 420)); ImageDraw.Draw(a).text((60, 300), ch.replace('…', '...'), font=f, fill=255, anchor='ls'); a = np.array(a)/255.; Y, X = np.where(a > .5); T._stamp(L.A, a[Y.min():Y.max()+1, X.min():X.max()+1], box[i], False, rot if np.isscalar(rot) else rot[i], sl); continue
                e = 1. if '!' in text else (.25 if '…' in text else .6); L.draw(ch, [box[i]], kind, w, rot=rot if np.isscalar(rot) else rot[i], slant=sl, seed=o.get('seed', 1)*17+n*7+i, lead=i == 0 and kind != 'ink' and ch in 'ТПГБЕTFE', shapes=o.get('shapes'), energy=o.get('energy', e))
            if 'at' in o and shift:                                               # слово стало короче - вернуть его в середину
                X0, X1 = np.where(ink.any(0))[0][[0, -1]]; X2, X3 = np.where((L.A > .3).any(0))[0][[0, -1]]; L.A = cv2.warpAffine(L.A.astype(np.float32), np.float32([[1, 0, round((X0+X1-X2-X3)/2)], [0, 1, 0]]), L.A.shape[::-1])
            for c, wd in o.get('outline', []): L.apply(im, NAMED.get(c, c), halo=(NAMED.get(c, c), wd, 1.))
            L.apply(im, col); ys, xs = np.where((L.A > .1) | ink); self.view.append((xs.min()-8, ys.min()-8, xs.max()+9, ys.max()+9)); small = [b[3]-b[1] for b in box]
            self.note(f"звук «{text}»: {kind} {w:.1f}px {why}, авторские: {''.join(text[i] for i in sorted(anch)) or '-'}{', зеркалом: '+''.join(t[0] for t in tot if t.endswith('*')) if any(t.endswith('*') for t in tot) else ''}" + (f" (кусков {len(C)}, букв в orig {len(orig)}: рисую все)" if orig and len(C) != len(orig) else ''))
            if max(small) < 5.2*w and any(c in 'ШЩЖЦЮФД' for c in text): self.note(f'  «{text}»: буквы плотные для такой толщины - проверь читаемость, иначе слово проще')

    def sheet(self, im, path, lost=(), cell=500, cols=3):
        """Лист проверки: слева оригинал, справа результат. Внизу вся страница: пропущенное видно только там."""
        T_ = []
        V = sorted((b for b in self.view if b not in self.balloons or b in self.look), key=lambda b: -(b[2]-b[0])*(b[3]-b[1])); more = len(V)-9; V = V[:9]      # реплики без замечаний видны на общем виде
        for b in V:
            H, W = im.shape[:2]; x0, y0, x1, y1 = max(0, int(b[0])), max(0, int(b[1])), min(W, int(b[2])), min(H, int(b[3])); k = min(cell/2/(x1-x0), 230/(y1-y0), 4.); z = lambda a: cv2.resize(a[y0:y1, x0:x1], (max(1, int((x1-x0)*k)), max(1, int((y1-y0)*k))), interpolation=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA); T_.append(np.hstack([z(self.src), np.full((max(1, int((y1-y0)*k)), 4, 3), (220, 0, 0), np.uint8), z(im)]))
        T_.sort(key=lambda a: -a.shape[0]); rows = [T_[i:i+cols] for i in range(0, len(T_), cols)]; out = np.full((sum(max(a.shape[0] for a in r)+8 for r in rows) or 1, cols*(cell+14), 3), 60, np.uint8); y = 0
        for r in rows:
            x = 0
            for a in r: out[y:y+a.shape[0], x:x+a.shape[1]] = a; x += cell+14
            y += max(a.shape[0] for a in r)+8
        a, b = self.src.copy(), im.copy(); t = max(2, a.shape[1]//400)
        for q in lost: cv2.rectangle(b, q[:2], q[2:], (255, 0, 0), t)
        w = (out.shape[1]-14)//2; f = min(1., w/a.shape[1], 1100/a.shape[0]); a, b = [cv2.resize(q, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) for q in (a, b)]; big = np.full((a.shape[0], out.shape[1], 3), 60, np.uint8); big[:, :a.shape[1]] = a; big[:, a.shape[1]+14:a.shape[1]+14+b.shape[1]] = b
        Image.fromarray(np.vstack([out, big])).save(path)

def _zoomed(o, k):
    """Координаты и размеры бланка - из пикселей исходного файла в увеличенную страницу."""
    f = lambda v: tuple(f(q) for q in v) if isinstance(v, (tuple, list)) else v*k if isinstance(v, (int, float)) else v
    return {a: (f(b) if a in ('at', 'area', 'limit', 'center', 'cap', 'width', 'boxes', 'grow', 'erase', 'wipe', 'by') else [(c, w*k) for c, w in b] if a == 'outline' else b) for a, b in o.items()}

def run(src, text=(), sfx=(), out=None, sheet=True, noise=3, scale=None, lang=None, credit=None, label=True, why='', fix=(), draw=False, **page):
    """src - страница; text=[(реплика, точка в бабле[, {опции}])]; sfx=[dict(text, orig, at=точка | area=бокс/многоугольник, color)];
    noise - шумоподавление waifu2x 0..3 или None (не трогать); scale - 1 или 2, по умолчанию 2 только для мелких страниц;
    lang - язык перевода ('ru', 'en', 'pt-BR', 'zh-TW'...), по умолчанию определяется по буквам; credit - имя переводчика, если текст не от Claude;
    label=False, why='причина' - без видимой плашки: только по прямой просьбе пользователя и с причиной из references/label.md. Без why плашка остаётся;
    fix=[dict(area, do='keep'|'paint'|'inpaint'|'clone', why)] или функция f(P) - исключения: правка одного места после стирания, до букв, см. references/exceptions.md;
    draw=True - рисовать звуки в манере автора (только по просьбе пользователя); по умолчанию звук набирается шрифтом в месте оригинала;
    sfx: areas=[...] вместо area - одно слово в нескольких местах;
    page - общие настройки реплик: font, caps, cap, air, tol, wide, slant, outline, vertical.
    В тексте реплики: *жирный наклонный*, ~наклонный~, #жирный#, / - свой перенос."""
    out = out or os.path.splitext(os.path.basename(src))[0]; T.LANG = G.code(lang) if lang else G.detect([t[0] for t in text]+[o['text'] for o in sfx]); T.MISSED.clear(); P = Page(src, noise, scale); P.draw = draw; k = P.k; sfx = [q for o in sfx for q in ([{**{a: b for a, b in o.items() if a != 'areas'}, **(z if isinstance(z, dict) else dict(area=z))} for z in o['areas']] if 'areas' in o else [o])]; clear = lambda o: {**o, 'outline': rings(o['outline'])} if 'outline' in o else o; sfx = [clear(o) for o in sfx]; text = [(*t[:2], clear(t[2])) if len(t) > 2 else t for t in text]; page = clear(page)
    if k != 1: sfx = [_zoomed(o, k) for o in sfx]; text = [(t[0], (t[1][0]*k, t[1][1]*k), _zoomed(t[2] if len(t) > 2 else {}, k)) for t in text]; page = _zoomed(page, k); fix = [q if callable(q) else _zoomed(q, k) for q in fix]
    if sfx: P.top = [(f if f.sum() < .7*B.full.sum() else B.full, f) for B, f in ((B, front(P.src, B)) for B in (balloon(P.src, t[1], (t[2] if len(t) > 2 else {}).get('tol', 26), (t[2] if len(t) > 2 else {}).get('limit')) for t in text))]
    P.sounds(list(sfx)); P.texts(list(text), **page) if text else None; P.fixes(fix); im = P.clean.copy(); P._set(im) if text else None; P._draw(im)
    for (a, b), c in T.MISSED.items():
        if b != 'playpen-sans': P.note(f"в шрифте {a} нет «{''.join(sorted(c))}»: "+(f'взято из {b}' if b else 'буквы заменены на ?, выбери другой font'))
    off = label is False and len(str(why).strip()) >= 8
    if not off: M_.put(im, P.view, T.LANG, credit)
    if off: P.note(f'плашка убрана по просьбе пользователя ({why}); запись об ИИ в данных файла осталась')
    elif not label: P.note('плашка оставлена: для label=False нужна причина в why, см. references/label.md')
    T.save(P.clean, f'{out}_clean.png', P.meta); T.save(im, f'{out}_{T.LANG}.png', M_.tag(P.meta, credit))
    lost = P.missed(sfx) if sfx else []
    if lost: P.note(f'НЕ ОБВЕДЕНО, похоже на звук ({len(lost)}): '+', '.join(str(tuple(int(round(q/k)) for q in b)) for b in lost[:12])+'. Красные рамки на общем виде: звук – добавить в sfx, рисунок – оставить')
    if sheet: P.sheet(im, f'{out}_check.png', lost)
    print('\n'.join([f'язык: {T.LANG}']+P.log)); print(f'готово: {out}_clean.png, {out}_{T.LANG}.png, {out}_check.png'); return P, im
