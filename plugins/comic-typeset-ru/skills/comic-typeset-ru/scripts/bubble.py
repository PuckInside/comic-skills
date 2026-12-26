"""Баблы: найти форму по одной точке, стереть буквы, уложить русский текст по форме.
Два независимых случая:
  целый бабл    - форма и центр берутся только из самого бабла;
  бабл у панели - часть контура съедена краем панели или белым полем: контур достраивается овалом, центр - у целого овала.
Второе правило включается только если найден срез (Bubble.cut), на целые баблы оно не влияет."""
import re, math, numpy as np, cv2
from scipy.optimize import least_squares
from PIL import Image, ImageDraw
import typeset as T

EL = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*int(r)+1,)*2)

class Bubble:
    """mask - где можно писать; center - середина; ink - буквы оригинала; bg - фон; cut - срезан ли панелью; box - бокс букв оригинала; rect - плашка."""
    def __init__(self, **k): self.__dict__.update(k)

# ---------- поиск ----------
def _bg(im, seed):
    """Цвет фона и ближайшая к точке точка фона (сама точка может стоять на букве)."""
    H, W = im.shape[:2]; x, y = (int(np.clip(v, 0, n-1)) for v, n in zip(seed, (W, H)))
    for R in (14, 22, 34):
        Y0, X0 = max(0, y-R), max(0, x-R); r = im[Y0:y+R+1, X0:x+R+1].astype(int); q = (r//10).reshape(-1, 3); u, inv, n = np.unique(q, axis=0, return_inverse=True, return_counts=True)
        if n.max() > .4*len(q): break
    bg = np.median(r.reshape(-1, 3)[inv.ravel() == n.argmax()], 0); a, b = np.where(np.abs(r-bg).max(2) < 9); j = ((a+Y0-y)**2+(b+X0-x)**2).argmin(); return bg, (int(b[j]+X0), int(a[j]+Y0))

def _holes(m):
    """Дырки буквы: у О, Р, В внутри тот же фон бабла, только отрезанный штрихом."""
    n, q = cv2.connectedComponents(np.pad(1-m, 1, constant_values=1), connectivity=4); return (q > 0)[1:-1, 1:-1] & (q != q[0, 0])[1:-1, 1:-1]

def _letters(im, bg, seed, reg):
    """Буквы вокруг точки: растём от ближайшей, пока зазор меньше полутора высот. reg - область фона, в которой они лежат."""
    dark = (np.abs(im.astype(int)-bg).max(2) > 45) & ~reg; n, l, s, c = cv2.connectedComponentsWithStats(dark.astype(np.uint8), connectivity=8); near = cv2.dilate(reg.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    rim = np.bincount(l[near & dark], minlength=n); H, W = reg.shape; cand = [i for i in range(1, n) if s[i, 4] > 4 and s[i, 3] < 95 and s[i, 2] < 260 and rim[i] and s[i, 0] > 0 and s[i, 1] > 0 and s[i, 0]+s[i, 2] < W and s[i, 1]+s[i, 3] < H and s[i, 2] < 14*max(6, s[i, 3])]
    if not cand: return [], s, l
    # буква окружена фоном бабла и другими буквами, а не рисунком
    thick = np.zeros(n); np.maximum.at(thick, l.ravel(), T._dt(dark).ravel()); cand = [i for i in cand if thick[i] < .24*s[i, 3]+2.2 and not (s[i, 2] > 40 and s[i, 4] < .13*s[i, 2]*s[i, 3])]      # пятна и росчерки - не буквы
    good = np.zeros(n, bool); good[cand] = True; art = dark & ~good[l]; ok = []
    for i in cand:
        x, y, w, h = s[i, :4]; q = np.s_[max(0, y-3):y+h+3, max(0, x-3):x+w+3]; me = (l[q] == i).astype(np.uint8); ring = cv2.dilate(me, np.ones((5, 5), np.uint8)) > 0
        if (art[q] & ring).sum() < .06*ring.sum() and ((near[q] | dark[q] | _holes(me)) & ring).sum() > .8*ring.sum(): ok.append(i)      # у контура бабла снаружи чужой фон
    if not ok: return [], s, l
    d = lambda i, p: max(max(s[i, 0]-p[0], 0, p[0]-s[i, 0]-s[i, 2]), max(s[i, 1]-p[1], 0, p[1]-s[i, 1]-s[i, 3]))
    big = [i for i in ok if s[i, 3] > 5] or ok; f = min(big, key=lambda i: d(i, seed))
    if d(f, seed) > 90: return [], s, l
    got = {f}; hh = float(max(8, s[f, 3])); q = [f]
    while q:
        a = q.pop(); A = s[a]
        for i in ok:
            if i in got: continue
            B = s[i]; gx = max(A[0]-B[0]-B[2], B[0]-A[0]-A[2]); gy = max(A[1]-B[1]-B[3], B[1]-A[1]-A[3])
            if gx < 1.5*hh and gy < 1.25*hh and s[i, 3] < 3.2*hh and (gx < .3*hh or gy < .1*hh or gx < hh and gy < .9*hh): got.add(i); q.append(i)
        hh = float(np.clip(np.median([s[i, 3] for i in got]), 7, 60))
    return sorted(got), s, l

def _core(reg, c, k=.42):
    """Тело бабла без хвостика, шипов и перемычек. Соседний слипшийся бабл отрезается."""
    d = T._dt(reg); n = np.s_[max(0, int(c[1])-14):int(c[1])+15, max(0, int(c[0])-14):int(c[0])+15]; r = d[n].max() if d[n].size else 0
    if r < 5: return reg
    rad = int(np.clip(k*r, 4, 26)); o = cv2.morphologyEx(np.pad(reg, rad+1).astype(np.uint8), cv2.MORPH_OPEN, EL(rad))[rad+1:-rad-1, rad+1:-rad-1]; _, l = cv2.connectedComponents(o); y, x = np.where(o > 0); j = ((x-c[0])**2+(y-c[1])**2).argmin(); return l == l[y[j], x[j]]

def _lobe(m, c):
    """Слипшиеся баблы: оставить тот, где текст; резать по перешейку."""
    d = T._dt(m); pk = (d == cv2.dilate(d, np.ones((25, 25), np.uint8))) & (d > max(12, .45*d.max())); n, _, _, ct = cv2.connectedComponentsWithStats(pk.astype(np.uint8)); P = [(x, y, d[int(y), int(x)]) for x, y in ct[1:]]
    if len(P) < 2: return m, None
    P.sort(key=lambda q: np.hypot(q[0]-c[0], q[1]-c[1])-.5*q[2]); x0, y0, r0 = P[0]; Y, X = np.mgrid[:m.shape[0], :m.shape[1]]; o = m.copy(); t = np.linspace(0, 1, 60)
    for x, y, r in P[1:]:
        if d[(y0+(y-y0)*t).astype(int), (x0+(x-x0)*t).astype(int)].min() < .74*min(r0, r): o &= (X-x0)**2+(Y-y0)**2-r0**2 <= (X-x)**2+(Y-y)**2-r**2
    return (o, np.array([x0, y0])) if m.sum() > o.sum() > .15*m.sum() else (m, None)

def _rows(ink):
    """Высота букв: медиана по кускам надписи."""
    _, _, s, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8); h = s[1:, 3]; h = h[h > 5]; return float(np.median(h)) if len(h) else 0.

def find(im, seed, tol=26, limit=None):
    """Пороги поиска рассчитаны на страницу шириной около 1000 px с буквами 12-30 px. Крупный скан ищем на уменьшенной копии.
    Один кадр с крупной надписью (буквы выше 34 px) или сбой поиска - повтор на копии, где буквы обычного размера."""
    f = min(im.shape[:2])/1000; f = f if f >= 1.3 else 1.; err = None
    try: B = _at(im, seed, tol, limit, f); h = _rows(B.ink)/f
    except (ValueError, IndexError, np.linalg.LinAlgError) as e: B, h, err = None, 0., e
    if B is not None and h <= 34: return B
    try: Q = _at(im, seed, tol, limit, f*(h/23 if h else 1.9))
    except (ValueError, IndexError, np.linalg.LinAlgError): Q = None
    if Q is not None and Q.box: return Q
    if B is None: raise err
    return B

def _at(im, seed, tol, limit, f):
    """Поиск на копии, уменьшенной в f раз; результат - в координатах страницы."""
    if f == 1: return _find(im, seed, tol, limit)
    H, W = im.shape[:2]; B = _find(cv2.resize(im, (round(W/f), round(H/f)), interpolation=cv2.INTER_AREA), (seed[0]/f, seed[1]/f), tol, limit and tuple(v/f for v in limit)); up = lambda m: cv2.resize(m.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) > .5
    near = cv2.dilate(B.ink.astype(np.uint8), np.ones((3, 3), np.uint8)); near = cv2.resize(near, (W, H), interpolation=cv2.INTER_NEAREST) > 0; B.ink = near & (np.abs(im.astype(np.int16)-B.bg.astype(np.int16)).max(2) > 45); B.mask, B.full, B.wall = up(B.mask), up(B.full) | B.ink, up(B.wall); B.center = tuple(v*f for v in B.center); B.box = B.box and tuple(int(v*f) for v in B.box); B.seed = tuple(int(v*f) for v in B.seed); return B

def _find(im, seed, tol=26, limit=None):
    H, W = im.shape[:2]; bg, sd = _bg(im, seed); D = np.abs(im.astype(np.int16)-bg.astype(np.int16)).max(2).astype(np.uint8)
    # точка внутри «О» или «А» не должна поймать дырку буквы: берём ту область фона, которой вокруг больше
    n, l = cv2.connectedComponents((D <= 14).astype(np.uint8), connectivity=4); w = np.s_[max(0, sd[1]-26):sd[1]+27, max(0, sd[0]-26):sd[0]+27]; v = np.bincount(l[w].ravel(), minlength=n); v[0] = 0
    if v.max() > 1.5*v[l[sd[1], sd[0]]]: a, b = np.where(l[w] == v.argmax()); a, b = a+w[0].start, b+w[1].start; j = ((a-sd[1])**2+(b-sd[0])**2).argmin(); sd = (int(b[j]), int(a[j]))
    def flood(t):
        n, l = cv2.connectedComponents((D <= t).astype(np.uint8), connectivity=4); return l == l[sd[1], sd[0]] if D[sd[1], sd[0]] <= t else np.zeros((H, W), bool)
    lv = [t for t in (9, 14, 20, tol) if D[sd[1], sd[0]] <= t <= max(tol, 14)] or [int(D[sd[1], sd[0]])]; reg = flood(lv[0])
    for t in lv[1:]:                                                            # шире допуск - пока бабл не потёк в похожий по цвету рисунок
        r = flood(t)
        if r.sum() > 1.12*reg.sum()+60: break
        reg = r
    if limit is not None: c = np.zeros((H, W), bool); c[max(0, int(limit[1])):int(limit[3]), max(0, int(limit[0])):int(limit[2])] = True; reg &= c
    got, s, l = _letters(im, bg, sd, reg)
    if not got: box = None; ink = np.zeros((H, W), bool); tc = np.array(sd, float)
    else:
        ink = np.isin(l, got); b = s[got]; box = (int(b[:, 0].min()), int(b[:, 1].min()), int((b[:, 0]+b[:, 2]).max()), int((b[:, 1]+b[:, 3]).max())); tc = np.array([(box[0]+box[2])/2, (box[1]+box[3])/2])
    full = reg.copy()
    for i in got: full[s[i, 1]:s[i, 1]+s[i, 3], s[i, 0]:s[i, 0]+s[i, 2]] = True      # буквы и дырки в них - тоже бабл
    # мелкие точки и просветы внутри
    inv = ~full; n, q, st, _ = cv2.connectedComponentsWithStats(inv.astype(np.uint8), connectivity=4); full |= np.isin(q, [i for i in range(1, n) if st[i, 4] < 60 and st[i, 0] > 0 and st[i, 1] > 0])
    edge = False
    if box: a, b, c, d = box; fr = np.r_[full[max(0, b-4), a:c], full[min(H-1, d+3), a:c], full[b:d, max(0, a-4)], full[b:d, min(W-1, c+3)]]; edge = fr.mean() < .72      # буквы выходят за ровную область: возможно, градиент
    ref = box or (sd[0]-20, sd[1]-10, sd[0]+20, sd[1]+10); core = _core(full, tc); y, x = np.where(core); bx = (x.min(), y.min(), x.max()+1, y.max()+1)
    if box:                                                                     # точки и чёрточки оригинала, не попавшие в группу букв
        hh = np.median(s[got, 3]); small = np.isin(l, [i for i in range(1, len(s)) if s[i, 3] < 1.3*hh and s[i, 2] < 1.6*hh and s[i, 4] < 1.2*hh*hh and box[0]-2.2*hh < s[i, 0]+s[i, 2]/2 < box[2]+2.2*hh and box[1]-1.2*hh < s[i, 1]+s[i, 3]/2 < box[3]+1.2*hh]); n, q = cv2.connectedComponents(small.astype(np.uint8), connectivity=8)
        hug = cv2.morphologyEx(core.astype(np.uint8), cv2.MORPH_CLOSE, EL(int(.6*hh)+1)) > 0; d = hug & (np.abs(im.astype(int)-bg).max(2) > 45) & ~ink; k = cv2.erode(hug.astype(np.uint8), EL(3)) > 0
        zone = np.zeros((H, W), bool); zone[max(0, int(box[1]-.35*hh)):int(box[3]+.35*hh), max(0, int(box[0]-hh)):int(box[2]+1.2*hh)] = True; m_, q_, s_, _ = cv2.connectedComponentsWithStats((d & k & zone).astype(np.uint8), connectivity=8); ink |= np.isin(q_, [i for i in range(1, m_) if s_[i, 3] < 1.5*hh and s_[i, 2] < 1.2*hh and s_[i, 4] > 5])
        ins = cv2.erode(core.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0; out_ = np.unique(q[small & ~ins]); ink |= small & ~np.isin(q, out_)
    # --- срезан ли бабл
    tw, th = ref[2]-ref[0], ref[3]-ref[1]; leak = bx[0] == 0 or bx[1] == 0 or bx[2] == W or bx[3] == H or core.mean() > .12 or core.sum() > 14*max(1, tw*th)+16000; rect = False; cut = False; center = None; wall = np.zeros((H, W), bool)
    if not leak:
        core, peak = _lobe(core, tc); y, x = np.where(core); bx = (x.min(), y.min(), x.max()+1, y.max()+1)
        area = core.sum()/((bx[2]-bx[0])*(bx[3]-bx[1])); rect = area > .93; side = [] if rect else _flat(im, core, bx)
        if side: cut = True; e = _oval(core | full, tc, ref, skip=side); center = e[:2]*.4+tc*.6 if e is not None else tc
    elif limit is None:
        cut = True; core, center, wall = _open_bubble(im, full, tc, ref)
    if center is None: center = _middle(core)
    if not leak and not cut and peak is not None: center = .3*center+.7*peak           # у слипшегося бабла середина - самое просторное место своей половины
    return Bubble(mask=core, full=full, center=tuple(map(float, center)), ink=ink, bg=bg, cut=cut, leak=leak, box=box, rect=rect, wall=wall, seed=sd, edge=edge)

def _middle(m):
    """Середина целого бабла: центр тяжести тела, чуть притянутый к самому просторному месту."""
    d = T._dt(m); y, x = np.where(m); w = d[y, x]; a = np.array([x.mean(), y.mean()]); b = np.array([(x*w).sum(), (y*w).sum()])/w.sum(); return (a+b)/2

# ---------- бабл у края панели ----------
def _flat(im, m, bx):
    """Прямые срезы: сторона бокса, вдоль которой контур идёт по линии, продолжающейся ЗА баблом (край панели)."""
    H, W = m.shape; g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(int); out = []; x0, y0, x1, y1 = bx
    for sd in 'lrtb':
        if sd in 'lr': e = np.array([(np.where(m[y])[0][0] if sd == 'l' else np.where(m[y])[0][-1]) if m[y, x0:x1].any() else -1 for y in range(y0, y1)]); t = np.arange(y0, y1)
        else: e = np.array([(np.where(m[y0:y1, x])[0][0]+y0 if sd == 't' else np.where(m[y0:y1, x])[0][-1]+y0) if m[y0:y1, x].any() else -1 for x in range(x0, x1)]); t = np.arange(x0, x1)
        ext = e.min() if sd in 'lt' else e.max(); L = len(t); near = np.abs(e-ext) <= max(3, .02*L)
        if near.sum() < .38*L: continue
        k, b = np.polyfit(t[near], e[near], 1)
        if abs(k) > .25: continue
        on = np.abs(e-(k*t+b)) <= 1.6
        if on.sum() < .42*L: continue
        lo, hi = t[on].min(), t[on].max(); r = []                               # продолжение линии по обе стороны
        for rng in (range(lo-34, lo-8), range(hi+9, hi+35)):
            v = []
            for q in rng:
                p = int(round(k*q+b)); i = [(q, p+j) if sd in 'lr' else (p+j, q) for j in range(-6, 7)]; i = [(a, c) for a, c in i if 0 <= a < H and 0 <= c < W]
                if len(i) > 8: z = np.array([g[a, c] for a, c in i]); v.append(np.abs(np.diff(z)).max() > 40)
            r.append(np.mean(v) if len(v) > 8 else 0)
        if max(r) > .7: out.append((sd, k, b))
    return out

def _rays(full, c, n=180, far=420):
    """Расстояние от центра до первого не-бабла по кругу."""
    a = np.linspace(0, 2*np.pi, n, endpoint=False); r = np.arange(2, far, 1.); X = np.round(c[0]+np.cos(a)[:, None]*r).astype(int); Y = np.round(c[1]+np.sin(a)[:, None]*r).astype(int); H, W = full.shape; ok = (X >= 0) & (X < W) & (Y >= 0) & (Y < H); v = np.where(ok, full[np.clip(Y, 0, H-1), np.clip(X, 0, W-1)], True); hit = ~v; d = np.where(hit.any(1), r[hit.argmax(1)], np.inf); return a, d

def _fit(P, F, tc, ref):
    """Овал по точкам контура P; F - точки, за которые он заходить не должен (рисунок за полем). Слабая привязка к месту оригинального текста."""
    tw, th = (ref[2]-ref[0])/2, (ref[3]-ref[1])/2; A = np.vstack([P, F]) if len(F) else P; s0 = np.array([tc[0], tc[1], tw*1.45+14, th*1.6+16])
    def f(v):
        cx, cy, a, b = v; r = lambda q: (np.abs((q[:, 0]-cx)/a)**2.2+np.abs((q[:, 1]-cy)/b)**2.2)**(1/2.2)-1; e = r(P)*min(a, b); o = [np.sqrt(2*(np.sqrt(1+(e/3.5)**2)-1))*3.5/np.sqrt(max(1, len(P)))*6]
        if len(F): o.append(np.minimum(0, r(F)*min(a, b))/np.sqrt(len(F))*8)
        o.append(np.array([(cx-tc[0])/2.2, (cy-tc[1])/2.2, max(0, 1.12*tw+4-a), max(0, 1.12*th+5-b)*1., (a-s0[2])*.035, (b-s0[3])*.035])); return np.concatenate(o)
    return least_squares(f, s0, bounds=([-1e4, -1e4, 8, 8], [1e4, 1e4, 600, 600])).x

def _oval(full, tc, ref, skip=()):
    a, d = _rays(full, tc); ok = np.isfinite(d); d = np.where(ok, d, 0); P = np.c_[tc[0]+np.cos(a)*d, tc[1]+np.sin(a)*d][ok]
    for sd, k, b in skip: P = P[np.abs((P[:, 0]-(k*P[:, 1]+b)) if sd in 'lr' else (P[:, 1]-(k*P[:, 0]+b))) > 4]
    return _fit(P, np.zeros((0, 2)), tc, ref) if len(P) > 20 else None

def _panel_lines(art, tc, ref, R=170):
    """Прямые края панелей рядом с текстом: (nx, ny, d), текст с отрицательной стороны."""
    H, W = art.shape; x0, y0, x1, y1 = max(0, int(ref[0]-R)), max(0, int(ref[1]-R)), min(W, int(ref[2]+R)), min(H, int(ref[3]+R)); a = art[y0:y1, x0:x1].astype(np.uint8); e = cv2.morphologyEx(a, cv2.MORPH_GRADIENT, np.ones((2, 2), np.uint8)); L = cv2.HoughLinesP(e, 1, np.pi/360, 40, minLineLength=42, maxLineGap=4); o = []
    for X0, Y0, X1, Y1 in (L.reshape(-1, 4) if L is not None else []):
        v = np.array([X1-X0, Y1-Y0], float); n = np.hypot(*v); v /= n; ang = abs(np.degrees(np.arctan2(v[1], v[0]))) % 180
        if min(ang % 90, 90-ang % 90) > 17: continue
        nn = np.array([-v[1], v[0]]); d = nn @ (np.array([X0+x0, Y0+y0])); s = nn @ tc-d
        if s > 0: nn, d, s = -nn, -d, -s
        if -s < 6: continue
        o.append((nn[0], nn[1], d, n))
    return o

def _open_bubble(im, full, tc, ref):
    """Бабл слился с белым полем: контур есть только со стороны рисунка. -> тело, центр, запретная зона."""
    H, W = full.shape; art = ~full; hh = max(9., (ref[3]-ref[1])/max(1, round((ref[3]-ref[1])/17.5))); a, d = _rays(full, tc); fin = np.isfinite(d); d = np.where(fin, d, 1e5); P = np.c_[tc[0]+np.cos(a)*d, tc[1]+np.sin(a)*d]; L = _panel_lines(art, tc, ref)
    on = np.zeros(len(P), bool)                                                   # точка на прямом крае панели - не контур бабла
    for nx, ny, q, n in L: on |= fin & (np.abs(P[:, 0]*nx+P[:, 1]*ny-q) < 2.5)
    tw, th = (ref[2]-ref[0])/2, (ref[3]-ref[1])/2; rr = 1/np.sqrt((np.cos(a)/(tw*1.41+44))**2+(np.sin(a)/(th*1.41+44))**2); near = fin & (d < 1.35*rr) & ~on; C = P[near]; F = P[fin & ~near]
    if len(C) < 12:                                                               # контура нет вовсе: место оригинальных букв
        e = np.array([tc[0], tc[1], tw*1.35+10, th*1.5+12])
    else:
        e = _fit(C, F, tc, ref)
        for _ in range(2):                                                        # выбросы: чужие баблы, выступы рисунка
            r = (np.abs((C[:, 0]-e[0])/e[2])**2.2+np.abs((C[:, 1]-e[1])/e[3])**2.2)**(1/2.2)-1; k = np.abs(r)*min(e[2], e[3]) < 9
            if 12 <= k.sum() < len(C): C = C[k]; e = _fit(C, F, tc, ref)
    Y, X = np.mgrid[:H, :W]; ov = (np.abs((X-e[0])/e[2])**2.2+np.abs((Y-e[1])/e[3])**2.2) <= 1.0; m = full & ov; wall = np.zeros((H, W), bool)
    for nx, ny, q, n in L:                                                        # за краем панели бабла не видно: писать можно до края, но не дальше
        s = C[:, 0]*nx+C[:, 1]*ny-q if len(C) else np.zeros(1)
        if (s > 5).sum() < 4 and abs(e[0]*nx+e[1]*ny-q) > 4 and ref[0]*nx+tc[1]*ny-q < 8 and ref[2]*nx+tc[1]*ny-q < 8+.02*W: wall |= (X*nx+Y*ny-q) > .1*hh
    n, l = cv2.connectedComponents(m.astype(np.uint8)); c = m[int(np.clip(e[1], 0, H-1)), int(np.clip(e[0], 0, W-1))]; y, x = np.where(m); j = ((x-tc[0])**2+(y-tc[1])**2).argmin(); return l == l[y[j], x[j]], e[:2]*.4+tc*.6, wall      # художник ставил текст по целому баблу: его место - вторая опора

# ---------- разметка текста ----------
class Font:
    """Обычный, *жирный наклонный* и ~наклонный~ в одной реплике. Ширины считаются один раз при высоте буквы 100."""
    REF = 100
    def __init__(self, name, wide=1., slant=0.):
        self.name, self.wide, self.slant = name, wide, slant; n = name.split(':'); w = float(n[1]) if len(n) > 1 and n[1].replace('.', '').isdigit() else 515 if n[0] == 'hand' else 400
        self.bold = name if '/' in name or name.endswith('.ttf') else ':'.join([n[0], str(int(min(800, max(740, w+210) if n[0] == 'hand' else 700)))]+n[2:]); self.fs = {}
    def get(self, b, sz):
        k = (b, sz)
        if k not in self.fs:
            try: self.fs[k] = T._font(self.bold if b else self.name, sz)
            except Exception: self.fs[k] = T._font(self.name, sz)
        return self.fs[k]
    def size(self, cap, ss):
        if not hasattr(self, 'em'): self.em = -self.get(False, 1000)[0].getbbox('Н', anchor='ls')[1]/1000
        return int(round(cap*ss/self.em))
    def tilt(self, b, i): return self.slant+(max(0., .2-self.slant) if i else 0)
    def width(self, runs):
        """Ширина строки в высотах заглавной буквы."""
        sz = self.size(self.REF, 1); return sum(self.get(b, sz)[k].getlength(g) for t, b, i in runs for k, g in T._runs(t))*self.wide/self.REF

def parse(text):
    """*жирный наклонный*, ~наклонный~, #жирный прямой#. 'Ты *ебаный псих...*' -> [[слово = [(кусок, жирный, наклонный)]], ...], свои переносы | None"""
    b = i = h = False; words = []; w = []; br = []
    for t in re.split(r'([*~#/ ])', text):
        if t == '*': b = not b
        elif t == '~': i = not i
        elif t == '#': h = not h
        elif t in (' ', '/'):
            if w: words.append(w); w = []
            if t == '/' and words: br.append(len(words))
        elif t: w.append((t, b or h, b or i))
    if w: words.append(w)
    out = []; mp = {}                                                             # длинное слово с дефисом можно рвать по дефису
    for k, w in enumerate(words):
        s = ''.join(x[0] for x in w); m = re.fullmatch(r'(\w{4,}-)(\w{4,}\W*)', s); mp[k] = len(out)
        if m and len(w) == 1 and not br: out += [[(m[1], *w[0][1:])], [(m[2], *w[0][1:])]]; out[-1].append('glue')
        else: out.append(w)
    return out, br

def line(words):
    """Слова -> куски строки с пробелами; пробел получает стиль соседа слева."""
    o = []
    for w in words:
        g = w[-1] == 'glue'; w = [q for q in w if q != 'glue']
        if o and not g: o.append((' ', *o[-1][1:]))
        o += w
    r = []
    for t, b, i in o:
        if r and r[-1][1:] == (b, i): r[-1] = (r[-1][0]+t, b, i)
        else: r.append((t, b, i))
    return r
plain = lambda words: ''.join(t for t, *_ in line(words))

# ---------- укладка по форме ----------
def _chords(m, c):
    """Для каждой строки пикселей: сколько места влево и вправо от центра."""
    H, W = m.shape; x = int(np.clip(round(c[0]), 0, W-1)); L = np.zeros(H); R = np.zeros(H)
    for y in np.where(m.any(1))[0]:
        v = m[y]; k = x
        if not v[k]:
            q = np.where(v)[0]; k = q[np.abs(q-x).argmin()]
            if abs(k-x) > 12: continue
        z = np.where(~v[:k+1])[0]; L[y] = c[0]-(z[-1]+1 if len(z) else 0); z = np.where(~v[k:])[0]; R[y] = (k+z[0] if len(z) else W)-c[0]
    return L, R

def _breaks(P):
    """Цена переноса после каждого слова: не рвать предлог со словом, лучше после знака препинания."""
    n = len(P); q = np.zeros(n)
    for i in range(n-1):
        a = P[i].lower(); b = re.sub(r'\W', '', P[i+1].lower()); w = re.sub(r'^\W+', '', a)
        if w in T.GLUE: q[i] += .8
        elif w in T.PRON: q[i] += .1
        if b in T.ENCL: q[i] += .7
        if re.search(r'[.!?\u2026]$', a): q[i] -= .1
        elif re.search(r'[,:;]$', a): q[i] -= .06
        elif i and re.search(r'[,.!?:;\u2026]$', P[i-1]): q[i] += .22+(.5 if len(w) < 3 else 0)               # одно слово после знака повисает в конце строки
        if P[i+1] in ('-', '\u2013', '\u2014'): q[i] += .4                         # тире не начинает строку
    return q

def layouts(words, br, F, B, cap, lead):
    """Лучшие разбивки: контур строк повторяет контур бабла (уменьшенная копия его формы), а не просто влезает."""
    n = len(words); P = [plain([w]) for w in words]; ref = lambda a, b: F.width(line(words[a:b]))*cap
    if br: e = [0]+br+[n]; e = sorted(set(e)); return [([words[a:b] for a, b in zip(e, e[1:])], 0.)]
    wd = np.array([ref(i, i+1) for i in range(n)]); sp = F.width([(' ', False, False)])*cap; glue = np.array([w[-1] == 'glue' for w in words]); cs = np.r_[0, np.cumsum(wd+np.where(glue, 0, sp))]; W = lambda a, b: cs[b]-cs[a]-(0 if glue[a] else sp)
    L, R = B.ch; H = len(L); ys = np.where((L+R) > 0)[0]; cy = B.center[1]; top, bot = cy-ys.min(), ys.max()-cy; half = max(8., min(top, bot) if not B.cut else (top+bot)/2); q = _breaks(P); total = cs[n]-sp; air = B.air; out = {}
    room = lambda y: 2*min(np.interp(np.clip(y+d, 0, H-1), np.arange(H), L) for d in (-cap/2, cap/2)) if B.rect else float(np.min([np.interp(np.clip(y+d, 0, H-1), np.arange(H), L+R) for d in (-cap/2, cap/2)]))
    for m in range(1, min(n, 11)+1):
        if (m-1)*lead+cap > 2*half+2: break
        off = (np.arange(m)-(m-1)/2)*lead; c = np.array([room(cy+o) for o in off])-2*air; s = min(1., (m*lead/2+.42*lead)/half); g = np.array([room(cy+o/s) for o in off])       # g - та же форма, сжатая до высоты блока
        if c.min() <= cap: continue
        g = np.maximum(g, .25*g.max()); g = g/g.max(); g = np.ones(m) if B.rect else g
        for t in np.linspace(.86, 1.5, 9)*total/g.sum():
            tg = t*g; INF = 1e9; C = np.full((m+1, n+1), INF); K = np.zeros((m+1, n+1), int); C[0, 0] = 0
            for i in range(m):
                for b in range(i+1, n-(m-i-1)+1):
                    for a in range(b-1, i-1, -1):
                        w = W(a, b)
                        if w > 1.02*c[i] and b-a > 1 or w > c[i]+1.4*air: break
                        if C[i, a] >= INF: continue
                        d = (w-tg[i])/tg[i]; v = C[i, a]+(1.25 if d > 0 else 1.)*d*d+(q[b-1]*.55 if b < n else 0)+(max(0, w-c[i])/cap)*.6
                        if v < C[i+1, b]: C[i+1, b] = v; K[i+1, b] = a
            if C[m, n] >= INF: continue
            e = [n]
            for i in range(m, 0, -1): e.append(K[i, e[-1]])
            e = tuple(e[::-1]); out[e] = 0
    res = []
    for e in out:
        w = np.array([W(a, b) for a, b in zip(e, e[1:])]); m = len(w); off = (np.arange(m)-(m-1)/2)*lead; s = min(1., (m*lead/2+.42*lead)/half); g = np.array([room(cy+o/s) for o in off]); c = np.array([room(cy+o) for o in off]); g = np.ones(m) if B.rect else np.maximum(g, .25*g.max())
        k = (w*g).sum()/(g*g).sum(); shape = np.sqrt((((w-k*g)/(k*g.max()))**2).mean())                                # расхождение с формой бабла
        saw = sum(max(0, min(w[:i].max(), w[i+1:].max())-w[i]-.05*w.max()) for i in range(1, m-1))/w.max()          # ёлочка
        bh = (m-1)*lead+cap; bal = abs(np.log(((w.max()+cap)/(bh+cap))/(1.25*(L+R).max()/(2*half))))                          # пропорции блока - как у бабла: в широком меньше строк, в круглом больше
        lone = (m > 1)*(max(0, .45-w[-1]/w.max())*2.2+max(0, .5-w[0]/w.max())*2.4); short = sum(1 for a, b in zip(e, e[1:]) if b-a == 1 and len(P[a].strip('.,!?\u2026-')) < 3)*(m > 1)*.45
        tri = (m > 2)*1.1*max(0, abs(w[0]-w[-1])/w.max()-.22-abs(g[0]-g[-1])/g.max())                              # блок не растёт треугольником
        res.append(([words[a:b] for a, b in zip(e, e[1:])], 2.4*shape+2.6*saw+.5*max(0, bal-.12)+sum(q[b-1] for b in e[1:-1])*.55+lone+short+tri+.05*m+.5*max(0, 2.2*air-(c-w).min())/cap))
    if not res: res = [([words], 9.)]
    return sorted(res, key=lambda r: r[1])[:12]

def _spot(L, F, B, cap, lead, need, allow=1.):
    """Место блока: ровно в центре; сдвиг - только если букве не хватает воздуха, и ровно на столько."""
    pts = []; m = len(L); dt = B.dt
    for i, ws in enumerate(L):
        r = line(ws); w = F.width(r)*cap/2; h = _hang(plain(ws), F, cap); y = (i-(m-1)/2)*lead; k = max(3, int(w/5)); xs = np.linspace(h-w, h+w, k); pts += [np.c_[xs, np.full(k, y-cap/2)], np.c_[xs, np.full(k, y+cap/2)], [[h-w, y], [h+w, y]]]
    pts = np.vstack(pts); H, W = dt.shape; c0 = np.array(B.center); c = c0.copy(); step = 3.; R = 18.; best = None
    while step >= .5:
        o = np.arange(-R, R+.1, step); ox, oy = [v.ravel() for v in np.meshgrid(o, o)]; ox = ox+c[0]; oy = oy+c[1]; X = np.round(pts[:, :1]+ox).astype(int); Y = np.round(pts[:, 1:]+oy).astype(int); ok = (X >= 0) & (X < W) & (Y >= 0) & (Y < H)
        g = np.where(ok, dt[np.clip(Y, 0, H-1), np.clip(X, 0, W-1)], 0).min(0); v = 3*np.minimum(g, need)-np.hypot(ox-c0[0], oy-c0[1])*allow; j = int(v.argmax()); best = (float(g[j]), float(ox[j]), float(oy[j])); c = np.array(best[1:]); R = step; step /= 2
    return best

def _hang(s, F, cap):
    """Точки и тире по краям строки почти не имеют веса: по центру стоят буквы."""
    a = re.match(r'[.\u2026\u00ab"\-]*', s).group(); b = re.search(r'[.,:;\u2026\u00bb"\-]*$', s).group()
    return float(np.clip(.25*(F.width([(b, False, False)])-F.width([(a, False, False)]))*cap, -2.5, 2.5)) if a != s else 0.

def fit(text, B, F, cap, lead):
    """-> dict: разбивка, место, зазор, оценка. cap - высота заглавной в px, lead - шаг строк в px."""
    words, br = text; res = []
    for L, q in layouts(words, br, F, B, cap, lead):
        g, x, y = _spot(L, F, B, cap, lead, B.need); res.append((q+1.1*max(0, B.need-g)/cap+.05*np.hypot(x-B.center[0], y-B.center[1])/cap, g, x, y, L))
        if len(res) > 7: break
    q, g, x, y, L = min(res, key=lambda r: r[0]); return dict(q=q, gap=g, x=x, y=y, lines=L, cap=cap, lead=lead, ok=g >= .72*B.need)

def prepare(B, cap, air, orig=None):
    """Нужный воздух: air высот буквы, но не больше, чем оставил художник."""
    m = B.mask & ~B.wall; m = m if m.any() else B.mask; B.dt = T._dt(m); B.ch = _chords(m, B.center); B.need = max(.5*cap, min(air*cap, orig if orig else 1e9, .55*B.dt.max())); B.air = .75*B.need; return B

def fit_page(items, cap, lead, floor=.86, low=.74):
    """items: [(текст, Bubble, Font, k)]; k - во сколько раз реплика в оригинале крупнее общего размера. Один размер на страницу: самый крупный, при котором
    просторно почти всем; единичный тесный бабл уменьшается сам и не тянет за собой страницу."""
    T_ = [parse(t) for t, *_ in items]; memo = {}
    def one(i, k):
        if (i, k) not in memo: t, B, F, z = items[i]; memo[i, k] = fit(T_[i], B, F, cap*k*z, lead*cap*k*z)
        return memo[i, k]
    S = [round(s, 2) for s in np.arange(1, floor-.001, -.03)]; k = S[-1]
    for s in S:
        if sum(one(i, s)['ok'] for i in range(len(items))) >= len(items)-max(1, .15*len(items)): k = s; break
    out = []
    for i in range(len(items)):
        r = one(i, k); s = k
        for z in (s-.03, s-.06, s-.09):                                         # чуть мельче, если разбивка от этого заметно лучше
            if z >= low and r['q'] > .3 and one(i, round(z, 2))['ok'] and one(i, round(z, 2))['q']+3*(s-z) < r['q']-.12: r = one(i, round(z, 2)); break
        while not r['ok'] and s-.03 >= low: s = round(s-.03, 2); n = one(i, s); r = n if n['ok'] or n['gap'] > r['gap']+.4 else r
        out.append(r)
    return out, k

def draw(im, r, F, color=(12, 12, 12), outline=None, ss=8):
    """Вклеить уложенную реплику."""
    cap, lead, L = r['cap'], r['lead'], r['lines']; W = int(max(F.width(line(w)) for w in L)*cap)+60; H = int(lead*len(L)+cap)+30; ix, iy = int(np.floor(r['x']-W/2)), int(np.floor(r['y']-H/2)); A = np.zeros((H*ss, W*ss), np.uint8); sz = F.size(cap, ss)
    for i, ws in enumerate(L):
        rs = line(ws); x = r['x']-ix-F.width(rs)*cap/2+_hang(plain(ws), F, cap); base = r['y']-iy+(i-(len(L)-1)/2)*lead+cap/2
        for t, b, it in rs:
            w = F.width([(t, b, it)])*cap; pad = 14; a = Image.new('L', (int((w/F.wide+2*pad)*ss), int(3*cap*ss))); d = ImageDraw.Draw(a); u = pad*ss; fs = F.get(b, sz)
            for f, g in T._runs(t): d.text((u, 2*cap*ss), g, font=fs[f], fill=255, anchor='ls'); u += fs[f].getlength(g)
            sl = F.tilt(b, it); M = np.float32([[F.wide, -sl, (x-pad*F.wide)*ss+sl*(2*cap-cap/2)*ss], [0, 1, (base-2*cap)*ss]]); A = np.maximum(A, cv2.warpAffine(np.array(a), M, (W*ss, H*ss), flags=cv2.INTER_LINEAR)); x += w
    dn = lambda z: cv2.resize(z, (W, H), interpolation=cv2.INTER_AREA)/255.
    if outline: T._blend(im, dn(cv2.dilate(A, EL(max(1, round(outline[1]*ss))))), ix, iy, outline[0])
    T._blend(im, dn(A), ix, iy, color); return im

# ---------- звук ровными рисованными буквами ----------
def _nz(rng, sh, s): return cv2.resize(rng.normal(size=(max(2, int(sh[0]/s[1])+2), max(2, int(sh[1]/s[0])+2))).astype(np.float32), (sh[1], sh[0]), interpolation=cv2.INTER_CUBIC)

def sound(im, text, C, M, color, dry=.35, seed=1, weight=None, slant=None, jitter=2.5, outline=()):
    """Буквы встроенного шрифта с щелями сухой кисти. Линия, рост букв и ширина слова - от букв оригинала (C: [(маска, бокс)]).
    dry - сухость кисти: -1 гладко, .35 как маркер, .7 рваная кисть."""
    B = np.array([c[1] for c in C], float); big = B[(B[:, 3]-B[:, 1]) > .5*np.median(B[:, 3]-B[:, 1])]; cx, cy, h = (big[:, 0]+big[:, 2])/2, (big[:, 1]+big[:, 3])/2, big[:, 3]-big[:, 1]; x0, x1 = B[:, 0].min(), B[:, 2].max(); y0, y1 = B[:, 1].min(), B[:, 3].max()
    n = len(text); up = (y1-y0) > 1.8*(x1-x0)                                     # слово идёт сверху вниз
    Y_, X_ = np.where(np.any([c[0] for c in C], 0))
    if up: k, b = np.polyfit(Y_, X_, 1); H = lambda u: (y1-y0)/n/1.02
    elif len(big) > 1:
        k, b = np.polyfit(cx, cy, 1); th = min(abs(math.atan(k)), .6); wd = big[:, 2]-big[:, 0]; h = np.maximum((h*math.cos(th)-wd*math.sin(th))/math.cos(2*th), .55*h) if th > .2 else h      # у повёрнутой буквы бокс выше самой буквы
        kh, bh = np.polyfit(cx, h, 1) if len(big) > 2 else (0, h.mean()); H = lambda u: float(np.clip(kh*u+bh, h.min(), h.max()))
    else: k, b, H = 0, cy[0], lambda u: float(h[0])
    cs = 1. if up else math.cos(math.atan(k))
    w0 = weight or float(np.clip(300+2600*M['stroke']/max(M['cap'], 1), 380, 800)); f = T._font(f'hand:{int(w0)}', 300); sl = float(np.clip(M['tilt'], -.1, .4)) if slant is None else slant; rng = np.random.default_rng(seed+7); G = []
    cap = -f[0].getbbox('Н', anchor='ls')[1]
    for ch in text:
        a = Image.new('L', (900, 900)); ImageDraw.Draw(a).text((300, 600), ch.replace('\u2026', '...'), font=f[0 if '\u0400' <= ch <= '\u04ff' else 1], fill=255, anchor='ls'); a = np.array(a); x = np.where(a.max(0) > 128)[0]; G.append(a[:, x[0]:x[-1]+1].astype(np.float32)/255)
    S = 4; HH, WW = im.shape[:2]; A = np.zeros((HH, WW), np.float32); lo, hi = (y0, y1) if up else (x0, x1); m = (np.arange(n)+.5)/n
    hs = np.array([H(lo+(hi-lo)*q) for q in m]); ws = np.array([g.shape[1]/cap for g in G])*hs; gp = .13*hs; tot = (hs*1.02).sum() if up else (ws.sum()+gp[:-1].sum())*cs; sq = float(np.clip((hi-lo-(0 if up else abs(math.sin(math.atan(k)))*hs.mean()))/tot, .62, 1.4)); u = (lo+hi)/2-tot*(1 if up else sq)/2
    px0, py0, px1, py1 = max(0, int(x0-60)), max(0, int(y0-60)), min(WW, int(x1+60)), min(HH, int(y1+60)); Q = np.zeros(((py1-py0)*S, (px1-px0)*S), np.float32)
    for g, hh, w, q in zip(G, hs, ws, gp):
        st = hh*1.02 if up else w*sq*cs; c = u+st/2; X, Y = (k*c+b, c) if up else (c, k*c+b); Y += rng.normal()*hh*.03; th = (0 if up else math.atan(k))+math.radians(rng.normal()*jitter); sh = g.shape; r = np.clip((np.arange(sh[0])-(600-cap))/cap, 0, 1)[:, None]
        z = _nz(rng, sh, (4, 260)); e = np.clip((r-.55)/.45, 0, 1)+.6*np.clip((.2-r)/.2, 0, 1); g = g*np.clip(1-np.clip((z*.9+e*1.3-2.25+dry)*3, 0, 1), 0, 1); yy, xx = np.mgrid[:sh[0], :sh[1]].astype(np.float32); g = cv2.remap(g, (xx+_nz(rng, sh, (18, 18))*cap*.01).astype(np.float32), (yy+_nz(rng, sh, (26, 40))*cap*.01).astype(np.float32), cv2.INTER_LINEAR)
        s_ = hh/cap; mm = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])@np.array([[s_*(min(1., .8*st/w) if up else sq), -s_*sl], [0, s_*(.86 if up else 1)]])*S; o = np.array([(X-px0)*S, (Y-py0)*S])-mm@np.array([sh[1]/2, 600-cap/2]); g = cv2.GaussianBlur(g, (0, 0), max(.1, .45/(s_*S))); Q = np.maximum(Q, cv2.warpAffine(g, np.hstack([mm, o[:, None]]).astype(np.float32), Q.shape[::-1], flags=cv2.INTER_LINEAR)); u += st+(0 if up else q*sq*cs)
    yy, xx = np.where(Q > .4)                                                     # слово стоит в габаритах оригинала
    if len(yy):
        a0, a1, b0, b1 = xx.min()/S+px0, xx.max()/S+px0, yy.min()/S+py0, yy.max()/S+py0; z = min(1., 1.06*(x1-x0)/(a1-a0), 1.12*(y1-y0)/(b1-b0)); z = max(z, .7); o = np.array([((x0+x1)/2-px0)*S, ((y0+y1)/2-py0)*S])-z*np.array([((a0+a1)/2-px0)*S, ((b0+b1)/2-py0)*S]); Q = cv2.warpAffine(Q, np.float32([[z, 0, o[0]], [0, z, o[1]]]), Q.shape[::-1], flags=cv2.INTER_AREA)
    dn = lambda a: cv2.resize(a, (px1-px0, py1-py0), interpolation=cv2.INTER_AREA)
    for c, w in outline: T._blend(im, dn(cv2.dilate(Q, EL(max(1, round(w*S))))), px0, py0, c)
    T._blend(im, dn(Q), px0, py0, color); return im
