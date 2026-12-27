"""Стиль букв оригинала: высота, толщина, наклон, регистр, цвет."""
import numpy as np, cv2
from PIL import Image, ImageDraw
import core as T, balloon as U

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
