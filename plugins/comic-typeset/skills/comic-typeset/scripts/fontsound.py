"""Звук шрифтом: слово целиком ставится в место оригинала. Угол, рост по длине слова, наклон, толщина, цвет и обводка снимаются с букв автора."""
import math
import numpy as np, cv2
from PIL import Image, ImageDraw
import typeset as T, bubble as U, lang as G

SHARP = 'reggae-one'                                                             # острые концы; кириллица, латиница, японский

def edge(im, ink, col, reach=26):
    """Обводка оригинала: ровный цвет вплотную вокруг букв, которого дальше от них нет. -> [((r,g,b), ширина)] | []"""
    y, x = np.where(ink)
    if len(y) < 30: return []
    q = np.s_[max(0, y.min()-reach):y.max()+reach+1, max(0, x.min()-reach):x.max()+reach+1]; d = cv2.distanceTransform((~ink[q]).astype(np.uint8), cv2.DIST_L2, 5); a = im[q].astype(int); near = a[(d > 1.2) & (d <= 2.8)]
    if len(near) < 30: return []
    c = np.median(near, 0); c = np.median(near[np.abs(near-c).max(1) < 60], 0) if (np.abs(near-c).max(1) < 60).mean() > .3 else c; hit = lambda lo, hi: (lambda v: float((np.abs(v-c).max(1) < 55).mean()) if len(v) > 20 else 0.)(a[(d > lo) & (d <= hi)])
    if np.abs(c-np.array(col)).max() < 70 or hit(1.2, 2.8) < .5: return []
    w = 2
    while w < reach-6 and hit(w, w+1) > .55: w += 1
    return [(tuple(int(v) for v in c), float(w))] if w < reach-6 and hit(w+4, w+9) < .6*hit(1.2, 2.8) else []      # цвет не кончился - это фон, а не обводка

def wide(ink):
    """Толщина основного штриха: тонкие хвосты и обрывки почти не считаются."""
    d = T._dt(ink); r = np.sort(d[(d == cv2.dilate(d, np.ones((3, 3), np.uint8))) & (d > .5)]); c = np.cumsum(r); return 2*float(r[np.searchsorted(c, c[-1]/2)]) if len(r) else 2.

def frame(ink, rot=None):
    """Направление слова и трапеция, в которую оно вписано. -> (угол, начало, оси, (u0, u1), верх(u), низ(u))"""
    Y, X = np.where(ink); p = np.c_[X, Y].astype(float); c = p.mean(0); q = p-c
    if len(q) > 6000: q = q[np.linspace(0, len(q)-1, 6000).astype(int)]
    span = lambda a: np.ptp(np.percentile(q@np.array([-math.sin(a), math.cos(a)]), (1, 99)))
    if rot is not None: a = math.radians(rot)
    else:
        w, v = np.linalg.eigh(np.cov(q.T)); a = math.atan2(v[1, 1], v[0, 1]); a = a-math.pi if a > math.pi/2 else a+math.pi if a <= -math.pi/2 else a
        if w[1] < 2.2*max(w[0], 1e-6): a = 0.                                    # почти квадрат: одна-две буквы, направления нет
        else: a = min(np.linspace(a-.3, a+.3, 41), key=lambda t: span(t)+.02*abs(t-a)*np.ptp(q@np.array([math.cos(a), math.sin(a)])))
        if abs(a) < .05 or abs(a) < .16 and span(a) > .93*span(0.): a = 0.          # короткое слово с П, Р, Т само по себе кажется косым
    e, n = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)]); u, v = q@e, q@n; u0, u1 = np.percentile(u, (.3, 99.7)); k = np.linspace(u0, u1, 6); m = []; h0 = np.ptp(np.percentile(v, (1, 99)))
    for l, r in zip(k, k[1:]):
        t = v[(u >= l) & (u <= r)]
        if len(t) > 15: lo, hi = np.percentile(t, (2, 98)); m.append(((l+r)/2, lo, hi))
    m = np.array(m) if m else np.array([[0, -h0/2, h0/2]]); m = m[(m[:, 2]-m[:, 1]) > .4*np.max(m[:, 2]-m[:, 1])]
    top, low = (np.polyfit(m[:, 0], m[:, j], 1) if len(m) > 2 else (0., float(np.median(m[:, j]))) for j in (1, 2)); H = lambda s: np.polyval(low, s)-np.polyval(top, s); g = [H(u0), H(u1)]; mid = np.median(m[:, 2]-m[:, 1])
    if min(g) < .35*mid or max(g) > 2.2*max(min(g), 1e-6): t = (np.polyval(top, 0)+np.polyval(low, 0))/2; s = (top[0]+low[0])/2; r = float(np.clip(g[1]/max(g[0], 1e-6) if min(g) > 0 else (2. if g[1] > g[0] else .5), .5, 2.)); gl, gr = 2*mid/(1+r), 2*mid*r/(1+r); L = u1-u0; kh = (gr-gl)/L; bh = gl-kh*u0; top, low = (s-kh/2, t-bh/2), (s+kh/2, t+bh/2)      # рост меняется не больше чем вдвое
    return a, c, (e, n), (u0, u1), top, low

def compose(text, font, slant=0., gap=.09, size=170):
    """Слово на белом листе: буквы шрифта с одинаковым просветом. -> (буквы 0..1, высота заглавной, где базовая линия)"""
    rt = G.rtl(T.LANG) and any(G.script(c) in ('arab', 'hebr') for c in text); F = T._font(font, size); rf = G.ref(T.LANG)[0]; rf = rf if any(G.script(c) == G.script(rf) for c in text) else ('H' if any(c.isascii() and c.isalpha() for c in text) else 'Н'); b = F.pick(rf).getbbox(rf, anchor='ls'); cap = -b[1] if rf in 'НH' else b[3]-b[1]; low = 0 if rf in 'НH' else b[3]
    joined = any(G.script(c) in G.JOINED or T.ud.combining(c) for c in text); parts = [text] if joined or rt else [c if c != '…' else '...' for c in text]; base = 2*size; out = []; x = 40.
    A = np.zeros((3*size, int(40*2+sum(F.getlength(t, rt)+gap*cap+60 for t in parts)+size)), np.uint8)
    for t in parts:
        if t == ' ': x += .34*cap; continue
        a = Image.new('L', (int(F.getlength(t, rt))+2*size, 3*size)); d = ImageDraw.Draw(a); z = float(size//2)
        for f, s, dr in F.runs(t, rt): d.text((z, base-low), s, font=f, fill=255, anchor='ls', direction=dr); z += f.getlength(s, direction=dr)
        a = np.array(a); k = np.where(a.max(0) > 60)[0]
        if not len(k): continue
        a = a[:, k[0]:k[-1]+1]; X = int(round(x)); A[:, X:X+a.shape[1]] = np.maximum(A[:, X:X+a.shape[1]], a); x += a.shape[1]+gap*cap
    A = A.astype(np.float32)/255
    if abs(slant) > .02: A = cv2.warpAffine(A, np.float32([[1, -slant, slant*base+max(0, slant)*0], [0, 1, 0]]), (A.shape[1]+int(abs(slant)*cap*2), A.shape[0]))
    k = np.where(A.max(0) > .3)[0]; return A[:, k[0]:k[-1]+1] if len(k) else A, cap, base

def _lean(ink, a, c):
    """Наклон букв относительно линии слова."""
    import page as P
    Y, X = np.where(ink); r = int(np.hypot(X-c[0], Y-c[1]).max())+6; M = cv2.getRotationMatrix2D((float(c[0]), float(c[1])), math.degrees(a), 1.); M[:, 2] += [r-c[0], r-c[1]]; z = cv2.warpAffine(ink.astype(np.float32), M, (2*r, 2*r)); m = P.metrics(z > .5, z); return (float(np.clip(m['tilt'], -.25, .35)), m) if m else (0., None)

def pose(ink, orig, rot=None):
    """-> (трапеция, столбиком ли). Крутая линия или почти квадрат: слово повёрнуто или прямые буквы стоят лесенкой? Берётся то, что больше похоже на оригинал."""
    fr = frame(ink, rot)
    if rot is not None or len(orig) < 2: return fr, False
    q = np.linalg.eigvalsh(np.cov(np.array(np.where(ink), float))); deg = math.degrees(fr[0]); square = q[1] < 3*max(q[0], 1e-6)
    if not square and abs(deg) < 50: return fr, False
    y, x = np.where(ink); k = min(1., 130/max(np.ptp(x), np.ptp(y), 1)); I = cv2.resize(ink[y.min():y.max()+1, x.min():x.max()+1].astype(np.float32), None, fx=k, fy=k, interpolation=cv2.INTER_AREA) > .35; I = np.pad(I, 30); J = cv2.dilate(I.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if I.sum() < 20: return fr, False
    todo = [(t, False) for t in ({round(deg), *range(-52, 53, 13)} if square else {round(deg), round(deg)+(180 if deg < 0 else -180)})]+[(None, True)]*int(np.ptp(y) > 1.6*np.ptp(x)); best = (-1., fr, False)
    for t, up in todo:
        f = frame(I, t); z = np.zeros(I.shape, np.float32); put(z, orig, I, f, 'hand:700', 0., stack=up, S=1); m = cv2.dilate((z > .4).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0; v = (J & m).sum()/max(1, (J | m).sum())+(.03 if up else (.05 if t == round(deg) else 0)-.15*max(0, abs(t)-45)/45)
        if v > best[0]: best = v, t, up
    return (fr if best[2] or best[1] is None else frame(ink, best[1])), best[2]

def put(A, text, ink, fr, font, slant, size=1., stack=False, stroke=None, S=3):
    """Нарисовать слово в трапеции fr на слое A (0..1). -> во сколько раз слово шире или уже своей естественной ширины"""
    a, c, (e, n), (u0, u1), top, low = fr; H_, W_ = A.shape; L = u1-u0; mid = (u0+u1)/2; hm = np.polyval(low, mid)-np.polyval(top, mid); pad = int(.35*max(L, hm))+12; Y, X = np.where(ink); x0, y0, x1, y1 = max(0, X.min()-pad), max(0, Y.min()-pad), min(W_, X.max()+pad), min(H_, Y.max()+pad); Q = np.zeros(((y1-y0)*S, (x1-x0)*S), np.float32); st = 1.; px = int(np.clip(1.15*hm*S/(max(1, len(text)) if stack else 1), 60, 600))
    def warp(G_, cap, base, quad):
        s = np.float32([[0, base-cap], [G_.shape[1], base-cap], [G_.shape[1], base], [0, base]]); d = np.float32([((p[0]-x0)*S, (p[1]-y0)*S) for p in quad]); return cv2.warpPerspective(cv2.GaussianBlur(G_, (0, 0), 1.), cv2.getPerspectiveTransform(s, d), Q.shape[::-1], flags=cv2.INTER_LINEAR)
    if stack:                                                                     # прямые буквы вдоль крутой линии
        ts = [t for t in text if t != ' ']; m = len(ts); y0_, y1_ = Y.min(), Y.max(); k, b = np.polyfit(Y, X, 1); step = (y1_-y0_)/m; v = np.arange(m); wd = [np.ptp(X[(Y >= y0_+i*step) & (Y <= y0_+(i+1)*step)]) if ((Y >= y0_+i*step) & (Y <= y0_+(i+1)*step)).any() else 0 for i in v]; wd = float(np.median(wd))-abs(k)*step
        for i, t in enumerate(ts):
            g, cap, base = compose(t, font, slant, size=px); h = step*.9*size; w = float(np.clip(wd, .55*h, 1.25*h))*size if t not in '!.,…-–—' else h*g.shape[1]/cap; cy = y0_+(i+.5)*step; cx = k*cy+b; Q = np.maximum(Q, warp(g, cap, base, [(cx-w/2, cy-h/2), (cx+w/2, cy-h/2), (cx+w/2, cy+h/2), (cx-w/2, cy+h/2)]))
    else:
        g, cap, base = compose(text, font, slant, size=px); nat = g.shape[1]/cap*hm; st = L/nat; z = float(np.clip(st, .7, 1.3)); hk = 1.
        if st < .7: hk = max(.62, st/.7)                                         # слово длиннее оригинала: ниже ростом
        elif st > 1.3: g, cap, base = compose(text, font, slant, gap=.09+min(.22, (st/1.3-1)*nat/hm/max(1, len(text)-1))); nat = g.shape[1]/cap*hm; z = float(np.clip(L/nat, .7, 1.3)); hk = min(1.12, max(1., L/nat/1.3))
        hw = nat*z*hk*size/2; P_ = []
        for u, side in ((mid-hw, 0), (mid+hw, 0), (mid+hw, 1), (mid-hw, 1)):
            uu = float(np.clip(u, u0-.1*L, u1+.1*L)); t, l = np.polyval(top, uu), np.polyval(low, uu); m_ = (t+l)/2; h_ = (l-t)*hk*size; P_.append(c+e*u+n*(m_+(h_/2 if side else -h_/2)))
        Q = warp(g, cap, base, P_)
    Q = np.clip((Q-.5)*3.5+.5, 0, 1)                                              # растянутый шрифт мылится: край снова резкий
    if stroke:                                                                    # толщина линии - как у автора, но буквы не слипаются
        m = (Q > .5).astype(np.uint8); d = cv2.distanceTransform(m, cv2.DIST_L2, 5); r = d[(d == cv2.dilate(d, np.ones((3, 3), np.uint8))) & (d > .5)]
        if len(r) > 9:
            t = float(np.clip(stroke*S/2-np.median(r), -.35*np.median(r), .045*hm*S))
            if abs(t) > .7: k_ = U.EL(max(1, round(abs(t)))); Q = cv2.dilate(Q, k_) if t > 0 else cv2.erode(Q, k_)
    A[y0:y1, x0:x1] = np.maximum(A[y0:y1, x0:x1], cv2.resize(Q, (x1-x0, y1-y0), interpolation=cv2.INTER_AREA)); return st

def halo(im, ink, area):
    """Обводка, которая замыкает буквы: её цвет, ширина и всё, что внутри неё, даже если буква к низу меняет цвет или стоит на фоне того же цвета.
    -> ((r,g,b), ширина, маска букв) | None"""
    if ink.sum() < 60: return None
    a = np.array(area, float); a = np.array([(a[0], a[1]), (a[2], a[1]), (a[2], a[3]), (a[0], a[3])]) if a.ndim == 1 else a; p = int(max(16, .3*np.ptp(a, 0).min())); (x0, y0), (x1, y1) = a.min(0).astype(int)-p, a.max(0).astype(int)+p+1; H, W = ink.shape; q = np.s_[max(0, y0):min(H, y1), max(0, x0):min(W, x1)]
    m = ink[q]; v = im[q].astype(int); col = np.median(v[m], 0); z = np.zeros(ink.shape, np.uint8); cv2.fillPoly(z, [a.astype(np.int32)], 1); own = z[q] > 0; z = cv2.dilate(z[q], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))) > 0; d = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5)
    ring = v[z & (d > 1.2) & (d < 9) & (np.abs(v-col).max(2) > 70)]; best = None
    if len(ring) < 60: return None
    n = np.bincount((ring//32*[64, 8, 1]).sum(1), minlength=512)
    for i in np.argsort(-n)[:6]:                                                  # частые цвета рядом с буквами; обводка - тот, что замыкает буквы
        if n[i] < .04*len(ring): break
        c = np.median(ring[(ring//32*[64, 8, 1]).sum(1) == i], 0); o = np.abs(v-c).max(2) < 62
        for _ in range(2): c = np.median(v[o & z], 0) if (o & z).any() else c; o = np.abs(v-c).max(2) < 62
        if not o.any() or np.abs(c-col).max() < 70: continue
        _, l = cv2.connectedComponents((~o).astype(np.uint8), connectivity=4); out = np.unique(np.concatenate([l[0], l[-1], l[:, 0], l[:, -1]])); full = np.bincount(l.ravel()); mine = np.bincount(l[m], minlength=len(full)); ok = (full > 12) & (mine > .15*full) & (np.bincount(l[own], minlength=len(full)) > .5*full); ok[0] = False; ok[out] = False; keep = np.where(ok)[0]
        let = np.isin(l, keep); got = let.sum()/m.sum()
        if got < .1 or got > 3: continue
        e = cv2.distanceTransform((~let).astype(np.uint8), cv2.DIST_L2, 5); hit = lambda lo, hi: float(o[(e > lo) & (e <= hi) & z].mean()) if ((e > lo) & (e <= hi) & z).sum() > 20 else 0.; w = 1
        while w < 20 and hit(w, w+1) > .5: w += 1
        if w > 13 or hit(w+4, w+10) > .4: continue                               # цвет не кончился: это фон, а не обводка
        got = float((e[o & z] < w+2.5).mean())                                       # чья это краска: обводки букв или рисунка вокруг
        if got < .6: continue
        if best is None or got > best[0]: best = got, c, w, let
    if best is None: return None
    out = np.zeros(ink.shape, bool); out[q] = best[3]; return tuple(int(k) for k in best[1]), float(best[2]), out

def shades(src, ink, col, fr):
    """Цвет букв сверху вниз. Один цвет - None, растяжка - список цветов по высоте."""
    core = cv2.erode(ink.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0; core = core if core.sum() > 40 else ink; Y, X = np.where(core); v = src[core].astype(float); _, c, (e, n), _, top, low = fr; q = np.c_[X, Y]-c; u = q@e; t, l = np.polyval(top, u), np.polyval(low, u); r = (q@n-t)/np.maximum(1, l-t); C = [np.median(v[(r >= a) & (r < a+.2)], 0) if ((r >= a) & (r < a+.2)).sum() > 20 else None for a in (0, .2, .4, .6, .8)]
    C = [k for k in C if k is not None]; return C if len(C) > 3 and np.abs(C[0]-C[-1]).max() > 45 else None

def draw(im, src, text, ink, col, outline=(), orig='', rot=None, size=1., slant=None, face=None, weight=None, sharp=False, many=False):
    """-> (маска букв, что сделано, во сколько раз слово длиннее места)"""
    fr, up = pose(ink, orig or text, rot); tl, M = _lean(ink, fr[0], fr[1]) if not up else (0., None); mid = sum(fr[3])/2; hm = np.polyval(fr[5], mid)-np.polyval(fr[4], mid); hm = np.ptp(np.where(ink)[0])/max(1, len(text)) if up else hm; st = float(np.clip(wide(ink), .13*hm, .34*hm)); text = ' '.join(text.split()); sl = tl if slant is None else slant
    font = face or (SHARP if sharp and all(G.script(c) in ('cyrl', 'latn') for c in text if c.isalpha()) else G.font(T.LANG, weight or float(np.clip(np.interp(st/hm, *U._hand_scale()), 450, 800)))); A = np.zeros(ink.shape, np.float32)
    try: T._font(font, 170).pick('Н')
    except RuntimeError: font = G.font(T.LANG, 760)
    k = put(A, text, ink, fr, font, sl, size, up, st); C = shades(src, ink, col, fr) if many else None; ys, xs = np.where(A > .02)
    if not len(ys): return A, 'пусто', 1.
    p = int(sum(w for _, w in outline))+4; b = max(0, ys.min()-p), ys.max()+p+1, max(0, xs.min()-p), xs.max()+p+1; q = np.s_[b[0]:b[1], b[2]:b[3]]; a = A[q]
    for c, w in outline: S = 3; z = cv2.resize(a, None, fx=S, fy=S, interpolation=cv2.INTER_LINEAR); T._blend(im, cv2.resize(cv2.dilate(z, U.EL(max(1, round(w*S)))), a.shape[::-1], interpolation=cv2.INTER_AREA), b[2], b[0], c)
    if C is None: T._blend(im, a, b[2], b[0], col)
    else:
        yy, xx = np.mgrid[b[0]:b[0]+a.shape[0], b[2]:b[2]+a.shape[1]]; r = np.stack([xx-fr[1][0], yy-fr[1][1]], -1); u = r@fr[2][0]; t, l = np.polyval(fr[4], u), np.polyval(fr[5], u); r = np.clip((r@fr[2][1]-t)/np.maximum(1, l-t), 0, 1); pos = np.linspace(.1, .9, len(C)); K = np.stack([np.interp(r, pos, [c[i] for c in C]) for i in range(3)], -1); z = im[q].astype(float); im[q] = np.clip(z*(1-a[..., None])+K*a[..., None]+.5, 0, 255).astype(np.uint8)
    return A, f"{font}, rot {round(math.degrees(fr[0]))}"+(', столбиком' if up else '')+(', растяжка цвета' if C else ''), 1/max(k, 1e-6)
