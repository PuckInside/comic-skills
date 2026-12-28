"""Манга: scan() находит и нумерует все надписи страницы, manga() стирает их и ставит перевод.
Отличия от комикса: текст идёт столбцами, баблы срастаются, надписи чёрные на чёрном рисунке. Поэтому буквы ищет сеть, обученная на манге, а не цвет."""
import hashlib, math, os, subprocess, tempfile, time
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
import core as T, lang as G, balloon as U, lettering as X, layout as Y, clean as C, sfx as S, mark, enhance as E

SHA = '1a86ace74961413cbd650002e7bb4dcec4980ffa21b2f19b86933372071d718f'
URL = 'https://github.com/zyddnys/manga-image-translator/releases/download/beta-0.3/comictextdetector.pt.onnx'
PAGE = 1300.                                                                      # высота страницы, под которую подобраны размеры в точках
_net = None
def say(*a): print(*a, flush=True)
def EL(r): return U.EL(max(0, int(round(r))))
def grow(m, r): return cv2.dilate(m.astype(np.uint8), EL(r)) > 0
def parts(m, k=8): return cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=k)

# ---------- поиск букв ----------
def letters(im):
    """Маска букв: и печатных, и рисованных."""
    global _net
    if _net is None:
        p = os.path.join(tempfile.gettempdir(), 'comictextdetector.onnx')
        if not os.path.exists(p) or os.path.getsize(p) < 9e7: say('скачиваю поиск текста, 95 МБ...'); subprocess.run(['curl', '-fsSL', '-o', p, URL], check=True, timeout=280)
        if hashlib.sha256(open(p, 'rb').read()).hexdigest() != SHA: os.remove(p); raise SystemExit('модель поиска текста скачалась повреждённой, запусти ещё раз')
        _net = cv2.dnn.readNetFromONNX(p)
    H, W = im.shape[:2]; N = 1024; out = np.zeros((H, W), np.float32)
    def go(y0, y1, x0, x1):
        a = im[y0:y1, x0:x1]; h, w = a.shape[:2]; k = N/max(h, w); b = cv2.resize(a, (round(w*k), round(h*k)), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC); c = np.zeros((N, N, 3), np.uint8); c[:b.shape[0], :b.shape[1]] = b
        _net.setInput(cv2.dnn.blobFromImage(c, 1/255., (N, N))); s = _net.forward(['seg'])[0][0, 0, :b.shape[0], :b.shape[1]]; q = out[y0:y1, x0:x1]; np.maximum(q, cv2.resize(s, (w, h), interpolation=cv2.INTER_LINEAR), out=q)
    go(0, H, 0, W)
    if max(H, W) > 1700:                                                          # крупный скан: ещё и по четвертям, иначе мелкие буквы теряются
        for y in (0, H-int(.56*H)):
            for x in (0, W-int(.56*W)): go(y, y+int(.56*H), x, x+int(.56*W))
    return out

class Item:
    """kind: bubble - реплика в бабле, hand - фраза от руки на рисунке, note - строки на экране или бумаге, sfx - звук."""
    def __init__(self, **k): self.__dict__.update(k)
    @property
    def box(self): y, x = np.where(self.ink); return int(x.min()), int(y.min()), int(x.max())+1, int(y.max())+1

def _groups(m, k, reach=.55, ratio=2.6):
    """Куски букв -> надписи: соседи близкого размера."""
    n, l, s, _ = parts(m); I = [i for i in range(1, n) if s[i, 4] > 8]; up = {i: i for i in I}; z = {i: max(s[i, 2], s[i, 3]) for i in I}
    def top(i):
        while up[i] != i: i = up[i]
        return i
    for a in range(len(I)):
        for b in range(a):
            i, j = I[a], I[b]; p, q = s[i], s[j]; gx = max(p[0]-q[0]-q[2], q[0]-p[0]-p[2], 0); gy = max(p[1]-q[1]-q[3], q[1]-p[1]-p[3], 0); u, v = sorted((z[i], z[j]))
            if math.hypot(gx, gy) < reach*max(u, .4*v) and v < max(ratio*u, 60 if v < 90 else 0): up[top(i)] = top(j)
    g = {}
    for i in I: g.setdefault(top(i), []).append(i)
    return [np.isin(l, v) for v in g.values()]

def _size(m):
    """Размер знака: куски знака сливаются, берётся середина."""
    s = parts(m)[2][1:]; v = np.maximum(s[:, 2], s[:, 3]); v = v[(v > 5) & (s[:, 4] > 12)]
    if not len(v): return 12.
    a = float(np.percentile(v, 75)); y, x = np.where(m)
    for q in (m.any(0)[x.min():x.max()+1], m.any(1)[y.min():y.max()+1]):          # ширина столбца или высота строки точнее размера куска
        e = np.flatnonzero(np.diff(np.r_[0, q.astype(int), 0])).reshape(-1, 2); w = (e[:, 1]-e[:, 0]); w = w[w > 6]
        if len(w) > 1 and w.max() < 1.7*a: return float(np.median(w))
    return a

def _upright(m, c):
    """Столбцы или строки: просветы между столбцами видны на проекции."""
    y, x = np.where(m); a = m[y.min():y.max()+1, x.min():x.max()+1]; gap = lambda p: float((p < .04*max(1, p.max())).mean()); v, h = gap(a.sum(0)), gap(a.sum(1)); return v >= h if abs(v-h) > .02 else a.shape[0] >= a.shape[1]

# ---------- баблы ----------
def _cut(reg, blocks, r):
    """Сросшиеся баблы: резать по хорде между вмятинами контура, если она проходит между столбцами. -> [(тело, [номера столбцов])]"""
    todo = [(reg, list(range(len(blocks))))]; done = []
    while todo:
        m, ids = todo.pop(); best = None
        if len(ids) > 1:
            k = cv2.morphologyEx(np.pad(m, 9).astype(np.uint8), cv2.MORPH_OPEN, EL(.35*r))[9:-9, 9:-9]; Cn = cv2.findContours(k, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
            P = max(Cn, key=len)[:, 0].astype(float) if Cn else np.zeros((0, 2)); root = math.sqrt(max(1, m.sum())); N = len(P); notch = []
            if N > 60:
                h = np.sort(cv2.convexHull(P.astype(np.int32), returnPoints=False).ravel())[::-1]
                try: F = cv2.convexityDefects(P.astype(np.int32).reshape(-1, 1, 2), h.reshape(-1, 1).astype(np.int32))
                except cv2.error: F = None
                for a, b, f, d in (F.reshape(-1, 4) if F is not None else ()):
                    if d/256 > .035*root: notch.append((int(f), d/256))
                for a, b, f, d in (F.reshape(-1, 4) if F is not None else ()):          # вторая вмятина в той же впадине
                    j = np.arange(a, b if b > a else b+N) % N
                    if len(j) < 12 or d/256 < .035*root: continue
                    u = P[b]-P[a]; q = np.abs((P[j]-P[a])@np.array([-u[1], u[0]]))/max(1e-6, np.hypot(*u)); pk = [i for i in range(4, len(q)-4) if q[i] == q[max(0, i-14):i+15].max() and q[i] > .035*root and abs(j[i]-f) > 14]; notch += [(int(j[i]), float(q[i])) for i in pk]
            pts = [np.argwhere(blocks[i])[:, ::-1].astype(float) for i in ids]
            def test(a, b, pen):
                nonlocal best
                d = b-a; L = np.hypot(*d)
                if L < 6: return
                t = np.linspace(.04, .96, 40); q = np.round(a+d*t[:, None]).astype(int)
                if grow(m, 2)[np.clip(q[:, 1], 0, m.shape[0]-1), np.clip(q[:, 0], 0, m.shape[1]-1)].mean() < .93: return
                nrm = np.array([-d[1], d[0]])/L; w = [((p-a)@nrm > 0).mean() for p in pts]
                if any(.06 < v < .94 for v in w) or not (min(w) < .5 < max(w)): return
                v = L/root+pen
                if best is None or v < best[0]: best = v, a, nrm, w
            for i, (p, dp) in enumerate(notch):
                for q, dq in notch[:i]:
                    if min(abs(p-q), N-abs(p-q)) > .06*N: test(P[p], P[q], -.25*min(1, min(dp, dq)/(.15*root)))
            if best is None:                                                      # вторая сторона стыка спрятана рамкой: от вмятины до ближайшего края напротив
                for p, dp in notch:
                    if dp < .06*root or m is not reg: continue
                    for q in range(0, N, 3):
                        if min(abs(p-q), N-abs(p-q)) > .15*N: test(P[p], P[q], .35)
        if best is None: done.append((m, ids)); continue
        _, a, nrm, w = best; yy, xx = np.where(m); side = (np.c_[xx, yy]-a)@nrm > 0
        for s in (True, False): q = np.zeros_like(m); q[yy[side == s], xx[side == s]] = True; todo.append((q, [i for i, v in zip(ids, w) if (v > .5) == s]))
    return done

def _columns(m, c, up):
    """Столбцы (или строки) надписи."""
    k = np.ones((max(3, int(1.1*c)), 3), np.uint8) if up else np.ones((3, max(3, int(1.1*c))), np.uint8); n, l, s, _ = parts(cv2.dilate(m.astype(np.uint8), k)); return [m & (l == i) for i in range(1, n) if (m & (l == i)).sum() > 6]

def _bubbles(im, m, k):
    """Ровная область вокруг букв, закрытая со всех сторон. -> [(тело, буквы, фон)]. Контур бывает разорван надписью или штрихом: тогда проход пережимается всё сильнее."""
    g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY); near = grow(m, 3*k) & ~grow(m, 1); H, W = g.shape; out = []; used = np.zeros_like(m)
    for light in (True, False):
        flat = (g > 222) if light else (g < 45); paper = ((g > 215) if light else (g < 45)) | m
        for r in (0, 2.5, 5, 9):
            q0 = paper & ~used; n, l, s, _ = parts(cv2.erode(np.pad(q0, 1).astype(np.uint8), EL(r*k))[1:-1, 1:-1] if r else q0, 4)
            hit = np.bincount(l[m], minlength=n); lit = np.bincount(l[near & flat], minlength=n); nr = np.bincount(l[near], minlength=n)
            for i in np.argsort(-hit):
                if i == 0 or hit[i] < 12 or lit[i] < .55*max(1, nr[i]) or s[i, 4] > .3*H*W: continue
                e = int(r*k)+3; a, b, w, h = s[i, :4]; a, b, c, d = max(0, a-e), max(0, b-e), min(W, a+w+e), min(H, b+h+e); q = l[b:d, a:c] == i
                if r: q = grow(q, r*k+1) & q0[b:d, a:c]
                f = np.zeros((d-b+2, c-a+2), np.uint8); f[1:-1, 1:-1] = q; cn = cv2.findContours(f, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]; cn = [max(cn, key=len)]; f[:] = 0; cv2.drawContours(f, cn, -1, 1, -1); f = f[1:-1, 1:-1] > 0; ink = m[b:d, a:c] & f & ~used[b:d, a:c]
                if ink.sum() < 12: continue
                y, x = np.where(ink); tb = (np.ptp(x)+20*k)*(np.ptp(y)+20*k); A = f.sum(); art = A-(q & f).sum(); hu = cv2.convexHull(cn[0]); solid = A/max(1, cv2.contourArea(hu)); per = cv2.arcLength(cn[0], True)/cv2.arcLength(hu, True); page = (a == 0)+(b == 0)+(c == W)+(d == H)
                if A > 9*tb+9000*k*k or art > .12*A or page > 2 or solid < (.62 if not r else .86) or per > (1.3 if not r else 1.18): continue
                full = np.zeros_like(m); full[b:d, a:c] = f; full &= ~used; ink = m & full; px = full & ~m & flat; used |= full; out.append((full, ink, np.median(im[px], 0) if px.sum() > 50 else np.array([255.]*3 if light else [0.]*3)))
    return out, used

def find(im):
    """Все надписи страницы: сверху вниз, справа налево. -> ({номер: Item}, маска букв)"""
    H, W = im.shape[:2]; k = max(.5, max(H, W)/PAGE); p = letters(im); m = p > .35; n, l, s, _ = parts(m); m = np.isin(l, 1+np.flatnonzero(s[1:, 4] >= 7*k*k)); L = []
    B, used = _bubbles(im, m, k); base = float(np.median([_size(i) for _, i, _ in B])) if B else 20*k
    for full, ink, bg in B:
        c = _size(ink); up = _upright(ink, c); bl = _columns(ink, c, up)
        if c > 2.1*base and len(B) > 3 or ink.sum() < 40*k*k: used &= ~full; continue      # крупный рисованный звук в замкнутом куске рисунка - не бабл
        for body, ids in _cut(full, bl, c):
            t = np.zeros_like(m)
            for i in ids: t |= bl[i]
            if t.sum() > 8: L.append(Item(kind='bubble', ink=t, body=body, full=full, bg=bg, c=_size(t), up=up))
    for t in _groups(m & ~used, k):
        y, x = np.where(t); w, h = np.ptp(x)+1, np.ptp(y)+1
        if max(w, h) < 11*k or min(w, h) < 4*k or t.sum() < 40*k*k or min(w, h) < .09*max(w, h): continue
        c = _size(t); L.append(Item(kind='art', ink=t, body=None, full=None, bg=None, c=c, up=_upright(t, c)))
    def key(q): x0, y0, x1, y1 = q.box; return q.kind != 'bubble', round((y0+y1)/2/(H/5.5)), -(x0+x1)/2
    L.sort(key=key); D = {}
    for i, q in enumerate(L): q.id = i+1; D[i+1] = q
    return D, m, k

COL = [(230, 60, 60), (40, 130, 240), (30, 160, 80), (200, 90, 220), (240, 140, 20), (20, 170, 180)]
NAME = dict(bubble='бабл', art='на рисунке')
def scan(src, out=None):
    """Лист с номерами: каждая надпись своим цветом. Ничего не меняет."""
    t0 = time.time(); im = E.load(src)[0]; D, _, _ = find(im); out = out or os.path.splitext(os.path.basename(src))[0]; z = max(1., min(2., 1900/max(im.shape[:2]))); v = im.copy()
    for j, q in enumerate(D.values()):
        c = np.array(COL[j % len(COL)]); v[q.ink] = c
        if q.body is not None: e = q.body & ~(cv2.erode(np.pad(q.body, 1).astype(np.uint8), EL(3))[1:-1, 1:-1] > 0); v[e] = c; f = q.body & ~q.ink & ~e; v[f] = (v[f]*.85+c*.15).astype(np.uint8)
    a = Image.fromarray(v).resize((round(im.shape[1]*z), round(im.shape[0]*z)), Image.LANCZOS); d = ImageDraw.Draw(a); f = ImageFont.load_default(24)
    for j, q in enumerate(D.values()): x0, y0, x1, y1 = q.box; s = str(q.id); w = d.textlength(s, font=f); x, y = min(a.width-w-6, max(2, x0*z-w-8)), max(2, y0*z-4); d.rectangle((x-3, y, x+w+3, y+27), fill=COL[j % len(COL)]); d.text((x, y), s, font=f, fill='white'); say(f"{q.id}: {NAME[q.kind]}, {x0},{y0}-{x1},{y1}, знак {q.c:.0f}px, {'столбцы' if q.up else 'строки'}")
    a.save(f'{out}_scan.png'); say(f'{out}_scan.png: надписей {len(D)}, {time.time()-t0:.0f} с'); return D

# ---------- рисование ----------
def _cover(shape, fn):
    """Покрытие букв 0..1: fn рисует чёрным по белому."""
    a = np.full((*shape, 3), 255, np.uint8); fn(a); return 1-a[..., 0].astype(np.float32)/255

def _ink(res, A, color, halo, w, over):
    """Буквы с обводкой; over - где лежат баблы, там букв не видно."""
    free = (1-over)[..., None]; r = res.astype(np.float32)
    if halo is not None and w > 0: e = cv2.GaussianBlur(cv2.dilate(A, EL(w)), (0, 0), .6)[..., None]*free; r = r*(1-e)+np.float32(halo)*e
    a = A[..., None]*free; res[:] = np.clip(r*(1-a)+np.float32(color)*a+.5, 0, 255).astype(np.uint8)

def _colors(im, ink):
    """Цвет букв и нужна ли обводка: белая у чёрных букв, чёрная у белых."""
    g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY); ring = grow(ink, 9) & ~grow(ink, 2); light = (g[ink] < 90).mean() < .35 and (g[ring] < 110).mean() > .25; core = ink & ((g > 200) if light else (g < 90)); mid = np.median(im[core if core.sum() > 20 else ink], 0); sat = np.ptp(mid) > 40; near = g[ring] if ring.any() else np.array([255])
    if light: return tuple(mid) if sat else (255, 255, 255), (12, 12, 12), True
    return tuple(mid) if sat else (12, 12, 12), (255, 255, 255), (near < 200).mean() > .06

def _frames(g, k):
    """Рамки кадров: длинные прямые чёрные линии. Их нельзя ни стирать, ни закрывать."""
    d = (g < 110).astype(np.uint8); n = int(150*k); t = int(14*k); a = np.zeros(g.shape, bool)
    for e in ((n, 1), (1, n)): q = cv2.morphologyEx(d, cv2.MORPH_OPEN, np.ones(e, np.uint8)); fat = cv2.morphologyEx(q, cv2.MORPH_OPEN, np.ones((t, t), np.uint8)); a |= (q > 0) & (fat == 0)
    return a

def _fit(t, zone, at, cap, F, lead=1.32):
    """Фраза на рисунке: горизонтальные строки, самый крупный размер, при котором они помещаются в рамку. Слова не рвутся."""
    y, x = np.where(zone); zw, zh = np.ptp(x)+1, np.ptp(y)+1; best = None
    for v in t:
        ws = X.parse(v.replace('\u00ad', ''))[0]; n = len(ws)
        for b in range(1 << max(0, min(n, 12)-1)):
            L = [[]]
            for i, w in enumerate(ws):
                L[-1].append(w)
                if b >> i & 1: L.append([])
            W = [F.width(X.line(l)) for l in L]; c = min(cap, .97*zw/max(W), .97*zh/(lead*(len(L)-1)+1)); q = math.log(c)-.25*float(np.std(W))/max(W)-.12*sum(len(X.plain([l[-1]])) < 4 and k_ < len(L)-1 for k_, l in enumerate(L))
            if best is None or q > best[0]: best = q, c, L, max(W)
    _, c, L, w = best; h = c*(lead*(len(L)-1)+1); cx = float(np.clip(at[0], x.min()+w*c/2, max(x.min()+w*c/2, x.max()-w*c/2))); cy = float(np.clip(at[1], y.min()+h/2, max(y.min()+h/2, y.max()-h/2))); return dict(cap=c, lead=lead*c, lines=L, x=cx, y=cy)

def _lines(shape, t, q, F, o):
    """Строки на экране или бумаге: столько, сколько дано через '/', от левого края, с наклоном оригинала."""
    W = [w.split() for w in t.split('/')]; n = len(W); y, x = np.where(q.ink); xm = x.mean(); S_ = np.arange(-.12, .121, .01); hist = lambda a, st: np.histogram(y-a*(x-xm), bins=np.arange(y.min()-60, y.max()+61, st))[0]
    sl = float(S_[int(np.argmax([np.square(hist(a, 2)).sum() for a in S_]))]) if np.ptp(x) > 3*q.c else 0.
    v = y-sl*(x-xm); lo, hi = np.percentile(v, (.5, 99.5)); h = np.bincount((v-v.min()).astype(int)); e = np.flatnonzero(np.diff(np.r_[0, (h > .1*np.percentile(h, 90)).astype(int), 0])).reshape(-1, 2); e = e[(e[:, 1]-e[:, 0]) > .35*(e[:, 1]-e[:, 0]).max()]+v.min()      # строки оригинала
    mid = [(a+b)/2 for a, b in e] if len(e) == n else [lo+(i+.5)*(hi-lo)/n for i in range(n)]; step = min(np.diff(mid)) if n > 1 else 1.35*(hi-lo); zx = np.where(q.zone.any(0))[0]; left = max(x.min(), zx[0]); right = zx[-1]-2
    w = lambda ws: F.width([(' '.join(ws), False, False)]); cap = o.get('cap') or min(.62*step, (right-left)/max(1e-6, max(w(z) for z in W))); A = np.zeros(shape, np.float32); d = math.degrees(math.atan(sl)) if abs(sl) > .02 else 0
    for z, m in zip(W, mid): cx = left+w(z)*cap/2; cy = m+sl*(cx-xm); a = _cover(shape, lambda v: X.draw(v, dict(cap=cap, lead=cap, lines=[X.parse(' '.join(z))[0]], x=cx, y=cy), F)); A = np.maximum(A, cv2.warpAffine(a, cv2.getRotationMatrix2D((cx, cy), -d, 1), shape[::-1], flags=cv2.INTER_CUBIC) if d else a)
    return np.clip(A, 0, 1)*q.zone, cap

def _sound(shape, w, ink, o, seed):
    """Звук. Стоячая надпись - буквы столбиком, каждая прямо; лежачая - по линии оригинала. Повёрнутых набок букв не бывает."""
    y, x = np.where(ink); P = np.c_[x, y].astype(float); c = P.mean(0); ax = np.linalg.svd(P[::max(1, len(P)//4000)]-c, full_matrices=False)[2][0]; bx, by = np.ptp(x)+1, np.ptp(y)+1
    if max(bx, by) < 1.25*min(bx, by) and 'dir' not in o: ax = np.array([1., 0.])      # почти квадрат: обычная строка
    ax = ax if (ax[1] > 0 if abs(ax[1]) > abs(ax[0]) else ax[0] > 0) else -ax; phi = abs(math.degrees(math.atan2(ax[1], ax[0]))); d = o.get('dir') or ('stack' if 58 <= phi <= 122 else 'steps' if 20 < phi < 160 else 'line'); w = w.replace(' ', '') if d == 'stack' and ' ' in w else w; n = len(w); f = o.get('font', 'hand:800'); rough = o.get('rough', .8); rg = np.random.default_rng(seed); A = np.zeros(shape, np.float32)
    if d == 'steps':                                                              # наискось: буквы стоят прямо, лесенкой
        x0, x1 = np.percentile(x, (.5, 99.5)); y0, y1 = np.percentile(y, (.5, 99.5)); wt = np.array([1.25 if ch in 'ШЩЖМЮФЫ' else .6 if ch in '!.-–—' else 1. for ch in w]); wt = wt/wt.sum()*(x1-x0); h = min(.72*(y1-y0), 1.6*(x1-x0)/n); u = x0; dn_ = ax[0]*ax[1] > 0
        for i, ch in enumerate(w):
            f_ = i/max(1, n-1); f_ = f_ if dn_ else 1-f_; cy = y0+h/2+f_*(y1-y0-h); ww = wt[i]*.93; q = np.array([u+wt[i]/2, cy+rg.uniform(-.03, .03)*h*rough]); kk = rg.uniform(-.06, .06)*rough; hx = np.array([math.cos(kk), math.sin(kk)])*ww/2; hy = np.array([-math.sin(kk), math.cos(kk)])*h/2*(.45 if ch in '-–—' else 1); u += wt[i]
            if ch.strip(): A = np.maximum(A, S.draw(shape, ch, [q-hx-hy, q+hx-hy], [q-hx+hy, q+hx+hy], seed*31+i, f, rough*.8, line=0, stretch=3.)[0])
        return A, float(h)
    if d == 'line':
        if phi > 45 and phi < 135 and o.get('dir'): ax = np.array([1., 0.])
        nr = np.array([-ax[1], ax[0]]); s, t = (P-c)@ax, (P-c)@nr; s0, s1 = np.percentile(s, (.3, 99.7)); K = 3 if n > 2 else 2; e = np.linspace(s0, s1, K+1); top, bot = [], []; tl, bl = np.percentile(t, (1.5, 98.5))
        for i in range(K+1):
            z = t[np.abs(s-e[i]) < .33*(s1-s0)]; a, b = np.percentile(z, (2, 98)) if len(z) > 30 else (tl, bl); a, b = (a+tl)/2, (b+bl)/2; top.append(c+ax*e[i]+nr*a); bot.append(c+ax*e[i]+nr*b)
        A = S.draw(shape, w, top, bot, seed, f, rough, line=0, stretch=o.get('stretch', 1.35))[0]; return A, float(bl-tl)
    lean = ax if abs(ax[1]) > .5 else np.array([0., 1.]); nr = np.array([lean[1], -lean[0]]); s, t = (P-c)@lean, (P-c)@nr; s0, s1 = np.percentile(s, (.3, 99.7)); hs = np.array([.45 if ch in '-–—.…~' else 1. for ch in w]); gap = .13; u = (s1-s0)*lean[1]/(hs.sum()+gap*(n-1)); wide = float(np.percentile(x-c[0]-(y-c[1])*lean[0]/lean[1], 96)-np.percentile(x-c[0]-(y-c[1])*lean[0]/lean[1], 4)); lw = o.get('wide', 1.)*np.clip(wide, .72*u, 1.15*u); u = min(u, 1.5*lw); H = u*(hs.sum()+gap*(n-1)); yy = -H/2; mid = c+lean*(s0+s1)/2
    for i, ch in enumerate(w):
        h = u*hs[i]; q = mid+lean*((yy+h/2)/lean[1]); g = S.glyph(ch, f, .035)[1] if ch.strip() else 1; ww = min(lw*(1.12 if ch in 'ШЩЖМЮФЫ' else 1.), max(.3, 1.35*g)*u if ch not in '-–—' else lw); k = rg.uniform(-.07, .07)*rough; hx = np.array([math.cos(k), math.sin(k)])*ww/2; hy = np.array([-math.sin(k), math.cos(k)])*h/2; sh = rg.uniform(-.05, .05)*lw*rough; q = q+[sh, 0]
        if ch.strip(): A = np.maximum(A, S.draw(shape, ch, [q-hx-hy, q+hx-hy], [q-hx+hy, q+hx+hy], seed*31+i, f, rough*.8, line=0, stretch=3.)[0])
        yy += h+gap*u
    return A, float(lw)

def _val(v):
    """'текст' | ['вар1', 'вар2'] | (текст, {опции}) -> (варианты, опции)"""
    t, o = v if isinstance(v, tuple) else (v, {}); return [t] if isinstance(t, str) else list(t), dict(o)

def manga(src, text, out=None, lang=None, skip=(), extra=(), keep=(), cap=None, credit=None, label=True, caps=True, font=None, scale=1, dry=False):
    """text = {номер со scan или рамка (x0,y0,x1,y1) / многоугольник: перевод}. Рамкой задаётся надпись на рисунке: все буквы внутри стираются, перевод встаёт на их место.
    skip - номера и рамки, которые не переводим; extra - рамки, где стереть ещё; keep - рисунок, который не трогать; scale=2 - увеличить готовую страницу вдвое."""
    t0 = time.time(); E.check(scale); out = out or os.path.splitext(os.path.basename(src))[0]; V = {k: _val(v) for k, v in text.items()}; T.LANG = G.code(lang) if lang else G.detect([v[0][0] for v in V.values()]); T.MISSED.clear(); im, meta, _ = E.load(src); D, m, k = find(im); shape = m.shape; H, W = shape; log = [f'язык {T.LANG}, страница {W}x{H}', E.note(shape, scale)]; J = []
    area = lambda a: C.poly(shape, [a]); done = np.zeros(shape, bool); g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY); front = C.poly(shape, keep) if keep else done.copy(); hold = front | _frames(g, k); bubs = np.zeros(shape, bool)
    for q in D.values():
        if q.kind == 'bubble' and q.id in V and V[q.id][1].get('kind', 'bubble') == 'bubble': bubs |= q.full
    for key, (t, o) in V.items():
        t = [Y.hyphenate(G.norm(v, T.LANG), T.LANG) if '/' not in v else G.norm(v, T.LANG) for v in t]; up = o.get('caps', caps); t = [G.upper(v, T.LANG) if up else v for v in t]
        if isinstance(key, int):
            if key not in D: log.append(f'  ! номера {key} на странице нет'); continue
            q = D[key]; q.zone = grow(q.ink, 3*k) if q.kind == 'art' else q.body
            if q.kind == 'art': x0, y0, x1, y1 = q.box; q.zone = area((x0-4*k, y0-4*k, x1+4*k, y1+4*k))
        else:
            z = area(key); q = Item(kind='art', ink=m & z & ~hold & ~(bubs if not o.get('over') else done), body=None, full=None, bg=None, id=key, zone=z)
            if q.ink.sum() < 30: q.ink = (g < 110) & z & ~hold; log.append(f'  ! «{t[0][:20]}»: поиск букв тут пуст, взято всё тёмное в рамке {key}. Проверь клин')
            q.c = _size(q.ink); q.up = _upright(q.ink, q.c)
            n, l, st, _ = parts((g < 100) & ~hold & ~bubs); hit = np.bincount(l[grow(q.ink, 1.5*k)], minlength=n); ins = np.bincount(l[z], minlength=n)
            for j in range(1, n):                                                 # недобранные куски букв: чёрное, что почти целиком внутри найденного, и крошки в рамке
                if st[j, 4] > 3 and (hit[j] > .5*st[j, 4] or ins[j] == st[j, 4] < 160*k*k): b = st[j]; w = l[b[1]:b[1]+b[3], b[0]:b[0]+b[2]] == j; q.ink[b[1]:b[1]+b[3], b[0]:b[0]+b[2]] |= w
        if o.get('kind') and o['kind'] != 'bubble': q.kind = 'art'
        done |= q.ink; J.append((q, t, o))
    # --- клин
    clean = im.copy(); rest = np.zeros(shape, bool)
    for q, t, o in J:
        if q.kind == 'bubble':
            inn = cv2.erode(q.full.astype(np.uint8), EL(2.2*k)) > 0; z = grow(q.ink, 2.6*k) & q.full; far = np.abs(im.astype(int)-q.bg).max(2) > 26; bx = q.box; r = np.zeros(shape, bool); p = int(.5*q.c); r[max(0, bx[1]-p):bx[3]+p, max(0, bx[0]-p):bx[2]+p] = True; n, l, s, _ = parts(far & q.full); touch = np.unique(l[far & q.full & ~inn]); dirt = np.isin(l, np.setdiff1d(np.unique(l[r & far & q.full]), touch)) & (l > 0); clean[(z & (inn | ~far)) | (z & np.isin(l, touch, invert=True)) | grow(dirt, 1.6*k) & q.full] = q.bg
            clean[q.ink] = q.bg
        else: rest |= grow(q.ink, 3.2*k)
    for a in extra:                                                               # ровная табличка закрашивается её цветом, рисунок - сетью
        z = area(a) & ~grow(bubs, 2.6*k) & ~hold; lum = g[z & (g > 200)]
        if len(lum) > .3*z.sum(): clean[z & (g < np.median(lum)-6)] = np.median(im[z & (g > 200)], 0); rest &= ~z
        else: rest |= grow(m & z, 3.2*k) | (z & (g < 110))
    over = np.zeros(shape, bool)
    for q in D.values():
        if q.kind == 'bubble' and (q.id in V or q.id in skip) and not (rest & ~grow(q.ink, 4*k) & q.full).sum() > .3*q.full.sum(): over |= q.full
    edge = (grow(over, 2.6*k) | grow(over, 4.5*k) & ~m) & ~over & (g < 120); shell = over | edge; rest &= ~hold & ~shell
    white = rest & ~grow((g < 236) & ~rest & ~shell, 9*k) & grow((g >= 236) & ~rest, 14*k)                                 # чистое белое поле: сеть тут только придумывает штрихи
    if rest.any() and not dry: 
        h = os.path.join(tempfile.gettempdir(), 'manga_'+hashlib.sha1(clean.tobytes()+rest.tobytes()).hexdigest()[:16]+'.png')      # клин помнится: правка текста не ждёт его заново
        if os.path.exists(h): clean, how = np.array(Image.open(h)), 'из памяти'
        else: clean, how = C.fill(clean, rest, (), None); Image.fromarray(clean).save(h)
        clean[white] = 255; log.append(f'фон под надписями: {how}, {time.time()-t0:.0f} с')
    # --- тайп
    res = clean.copy(); soft = cv2.GaussianBlur((shell | front | _frames(g, k)).astype(np.float32), (0, 0), .6); boxes = []
    for i, (q, t, o) in enumerate(J):
        if q.kind == 'bubble': continue
        words = len(t[0].replace('/', ' ').replace('\u00ad', '').split()); kind = o.get('kind') or ('lines' if '/' in t[0] else 'sound' if words == 1 and len(t[0]) < 8 and q.c > 18*k else 'text'); col, halo, need = _colors(im, q.ink); col = C.colour(im, o['color']) if 'color' in o else col; halo = C.colour(im, o['halo']) if 'halo' in o else halo
        zone = area(o['at']) if 'at' in o else q.zone; ov = soft if not o.get('over') else soft*0; wd = o.get('width')
        if kind == 'sound':
            ink = q.ink if 'at' not in o else zone; A, sz = _sound(shape, t[0].replace('\u00ad', ''), ink, o, i+1); wd = wd if wd is not None else np.clip(.055*sz, 2*k, 5*k)
        elif kind == 'lines':
            F = X.Font(o.get('font', 'hand:620:80'), o.get('wide', .92), o.get('slant', 0.)); A, sz = _lines(shape, t[0].replace('\u00ad', ''), q, F, o); wd = wd if wd is not None else (2.2*k if need else 0); log.append(f'    строки «{t[0][:24]}»: буква {sz:.0f}px')
        else:
            F = X.Font(o.get('font', 'hand:760:80'), o.get('wide', .92), o.get('slant', 0.)); yy, xx = np.where(zone if 'at' in o else q.ink); inn = zone & ~grow(_frames(g, k), 4*k); n, l, st, _ = parts(inn, 4); inn = l == 1+st[1:, 4].argmax() if n > 1 else zone; f = _fit(t, inn, ((xx.min()+xx.max())/2, (yy.min()+yy.max())/2), o.get('cap', min(.62*q.c, 60*k)), F); a = o.get('angle', 0); A = _cover(shape, lambda z: X.draw(z, f, F)); wd = wd if wd is not None else max(2.2*k, .13*f['cap'])
            if a: A = cv2.warpAffine(A, cv2.getRotationMatrix2D((f['x'], f['y']), -a, 1), (W, H))
            log.append(f"    {' / '.join(X.plain(w) for w in f['lines'])}  | на рисунке, буква {f['cap']:.0f}px"+(' <- МЕЛКО, короче или больше место' if f['cap'] < 9*k else ''))
        _ink(res, A, col, halo, wd, ov); y, x = np.where(A > .3)
        if len(x): boxes.append((int(x.min()), int(y.min()), int(x.max()), int(y.max()), False))
    Bs = [(q, t, o) for q, t, o in J if q.kind == 'bubble']; boxes += _bubbles_text(res, Bs, D, cap, font, k, log)
    # --- проверка полноты
    left = m & ~grow(done, 2*k)
    for a in skip: left &= ~(grow(D[a].ink, 2) if isinstance(a, int) and a in D else area(a) if not isinstance(a, int) else left & False)
    for q in D.values():
        z = left & q.ink
        if z.sum() > .5*q.ink.sum() and z.sum() > 60*k*k: log.append(f"  ! НЕ ПЕРЕВЕДЕНО: {q.id}, {NAME['bubble' if q.kind == 'bubble' else 'art']} {q.box}: дай перевод или внеси в skip")
    off = mark.released(label)
    if not off: mark.put(res, [b[:4] for b in boxes], T.LANG, credit)
    if label is not True: log.append('без плашки; запись об ИИ в данных файла осталась' if off else 'плашка остаётся, см. references/label.md')
    T.save(E.upscale(clean, scale), f'{out}_clean.png', meta); T.save(E.upscale(res, scale), f'{out}_{T.LANG}.png', mark.tag(meta, credit)); f = min(1.3, 1500/H); z = lambda a: cv2.resize(a, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC); T.save(np.hstack([z(im), np.full((z(im).shape[0], 12, 3), 60, np.uint8), z(res)]), f'{out}_check.png'); log.append(f'готово за {time.time()-t0:.0f} с: {out}_{T.LANG}.png, {out}_clean.png, {out}_check.png'); say('\n'.join(log)); return res

def _bubbles_text(im, L, D, cap, font, k, log):
    """Реплики: один размер на страницу, форма бабла, у каждой половины сросшегося бабла - свой текст."""
    if not L: return []
    c = float(np.median([q.c for q, _, _ in L])); hand = font or 'hand:560:60'; base = cap or .74*c; old = Y.AIR, Y.AIR_MIN, Y.WIDE; Y.AIR, Y.AIR_MIN, Y.WIDE = .8, .5, .85; I = []; fonts = {}
    try:
        for q, t, o in L:
            m = q.body; r = float(T._dt(m).max()); b = cv2.morphologyEx(np.pad(m, 40).astype(np.uint8), cv2.MORPH_OPEN, EL(min(30, .3*r)))[40:-40, 40:-40] > 0; n, l, s, _ = parts(b, 4); b = l == 1+s[1:, 4].argmax() if n > 1 else m; y, x = np.where(b); rect = b.sum() > .93*(np.ptp(x)+1)*(np.ptp(y)+1)
            ctr = o.get('center') or tuple(U._middle(b)); B = U.Bubble(mask=b, full=b, center=tuple(map(float, ctr)), ink=q.ink, bg=q.bg, cut=False, leak=False, box=q.box, rect=rect, wall=b & False, oval=None); z = q.c/c if len(t[0]) > 1 and q.c/c > 1.3 and t[0].strip('!?… .') else 1.; z = o['cap']/base if o.get('cap') else min(z, 2.2); nm = o.get('font', hand); F = fonts.setdefault((nm, o.get('wide', .95), o.get('slant', 0.)), X.Font(nm, o.get('wide', .95), o.get('slant', 0.))); I.append((t, B, F, z*F.k))
        own = [Y.page([v], base, 1.36, low=.5, fixed=[])[1] for v in I]; free = [v for v, (_, _, o) in zip(own, L) if not o.get('cap')] or own; s = float(np.clip(np.percentile(free, 30), .8, 1.)); R = []; who = None      # общий размер; тесный бабл мельчает один, не утягивая страницу
        for v, w in zip(I, own): z = min(s, w); R += Y.page([(*v[:3], v[3]*z)], base, 1.36, low=.97, fixed=[])[0]; R[-1]['s'] = z
    finally: Y.AIR, Y.AIR_MIN, Y.WIDE = old
    log.append(f'реплик {len(L)}: буква {s*base:.1f}px (знак оригинала {c:.0f}px)'); boxes = []
    if who is not None and s < .85: log.append(f'  мельче из-за {L[who][0].id} «{L[who][1][0][:24]}»: дай вариант короче')
    for (q, t, o), r, (_, B, F, z) in zip(L, R, I):
        dark = np.mean(q.bg) < 110; X.draw(im, r, F, C.colour(im, o['color']) if 'color' in o else (255,)*3 if dark else (12,)*3); bad = [] if r['ok'] else ['ТЕСНО']; bad += ['КРИВО'] if r['q'] > 2.2 else []; bad += [f"мельче страницы: {r['s']:.0%}"] if r['s'] < .88*s and z < 1.3 else []; bad += ['ПЕРЕНОС'] if any(w and 'shy' in w[-1] for w in r['lines']) else []
        log.append(f"  {'!' if bad else ' '} {q.id}: {' / '.join(X.plain(w) for w in r['lines'])}  | воздух {r['air']:.1f}, ширина {r['part']:.0%}"+(f" <- {', '.join(bad)}" if bad else '')); y, x = np.where(B.mask); boxes.append((int(x.min()), int(y.min()), int(x.max())+1, int(y.max())+1, bool(bad)))
    return boxes
