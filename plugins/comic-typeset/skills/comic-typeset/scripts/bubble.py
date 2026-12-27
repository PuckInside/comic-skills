"""Баблы: найти форму по одной точке, стереть буквы, уложить русский текст по форме.
Три независимых случая:
  целый бабл    - форма и центр берутся только из самого бабла;
  бабл у панели - часть контура съедена рамкой, краем картинки или соседом: контур достраивается овалом, центр - у целого овала;
  бабл в поле   - слился с белым полем между панелями без рамки: центр - у видимой части, до линии панели.
Второе правило включается только если найден срез (Bubble.cut), на целые баблы оно не влияет."""
import re, math, numpy as np, cv2
from scipy.optimize import least_squares
from PIL import Image, ImageDraw, features
import typeset as T, lang as L_

EL = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*int(r)+1,)*2)

class Bubble:
    """mask - где можно писать; center - середина; ink - буквы оригинала; bg - фон; cut - срезан ли панелью; box - бокс букв оригинала; rect - плашка."""
    def __init__(self, **k): self.__dict__.update(k)

# ---------- поиск ----------
def _bg(im, seed):
    """Фон под точкой. Точка на жирной букве даёт цвет буквы: тогда берём самый заметный другой цвет вокруг."""
    bg, sd = _near(im, seed); H, W = im.shape[:2]; x, y = sd; R = 70; w = np.s_[max(0, y-R):y+R+1, max(0, x-R):x+R+1]; r = im[w].astype(int); lab = lambda c: cv2.connectedComponents((np.abs(r-c).max(2) <= 14).astype(np.uint8), connectivity=4)[1]; l = lab(bg); me = l == l[y-w[0].start, x-w[1].start]
    if me.sum() > 1500 or not me.any(): return bg, sd
    o = r[np.abs(r-bg).max(2) > 60]
    if len(o) < 4*me.sum(): return bg, sd
    u, n = np.unique(o//10, axis=0, return_counts=True); c = np.median(o[(o//10 == u[n.argmax()]).all(1)], 0); l = lab(c); k = np.bincount(l.ravel()); k[0] = 0; a, b = np.where(l == k.argmax()); d = (a+w[0].start-y)**2+(b+w[1].start-x)**2; j = d.argmin()
    return (c, (int(b[j]+w[1].start), int(a[j]+w[0].start))) if k.max() > 4*me.sum() and k.max() > 1500 and d[j] < 30**2 else (bg, sd)

def _near(im, seed):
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
            if gx < (2.1 if gy < -.6*min(A[3], B[3]) else 1.5)*hh and gy < 1.25*hh and s[i, 3] < 3.2*hh and (gx < .3*hh or gy < .1*hh or gx < hh and gy < .9*hh): got.add(i); q.append(i)
        hh = float(np.clip(np.median([s[i, 3] for i in got]), 7, 60))
    return sorted(got), s, l

def _core(reg, c, k=.42):
    """Тело бабла без хвостика, шипов и перемычек. Соседний слипшийся бабл отрезается."""
    d = T._dt(reg); n = np.s_[max(0, int(c[1])-14):int(c[1])+15, max(0, int(c[0])-14):int(c[0])+15]; r = d[n].max() if d[n].size else 0
    if r < 5: return reg
    rad = int(np.clip(k*r, 4, 26)); o = cv2.morphologyEx(np.pad(reg, rad+1).astype(np.uint8), cv2.MORPH_OPEN, EL(rad))[rad+1:-rad-1, rad+1:-rad-1]; _, l = cv2.connectedComponents(o); y, x = np.where(o > 0); j = ((x-c[0])**2+(y-c[1])**2).argmin(); return l == l[y[j], x[j]]

def _neck(d, p, q):
    """Самое узкое место на самом просторном пути между точками p и q (половина ширины)."""
    lo, hi = 0., float(min(d[p], d[q]))
    for _ in range(9):
        t = (lo+hi)/2; _, l = cv2.connectedComponents((d >= t).astype(np.uint8)); lo, hi = (t, hi) if l[p] and l[p] == l[q] else (lo, t)
    return lo

def _lobe(m, c):
    """Слипшиеся баблы: оставить тот, где точка c; резать по перешейку. Перешеек - место, которое нельзя обойти: вытянутый или надкусанный бабл не делится."""
    f = max(1., np.sqrt(m.sum()/40000)); k = cv2.resize(m.astype(np.uint8), None, fx=1/f, fy=1/f, interpolation=cv2.INTER_NEAREST) > 0 if f > 1 else m; d = T._dt(k); pk = (d == cv2.dilate(d, np.ones((25, 25), np.uint8))) & (d > max(12/f, .4*d.max())); n, _, _, ct = cv2.connectedComponentsWithStats(pk.astype(np.uint8)); ys, xs = np.where(pk); P = []
    for x, y in ct[1:]: j = ((xs-x)**2+(ys-y)**2).argmin(); P.append((int(xs[j]), int(ys[j]), float(d[ys[j], xs[j]])))
    if len(P) < 2: return m, None
    P.sort(key=lambda q: np.hypot(q[0]-c[0]/f, q[1]-c[1]/f)-.5*q[2]); x0, y0, r0 = P[0]; Y, X = np.mgrid[:m.shape[0], :m.shape[1]]/np.float64(f); o = m.copy()
    for x, y, r in P[1:]:
        if _neck(d, (y0, x0), (y, x)) < .74*min(r0, r): o &= (X-x0)**2+(Y-y0)**2-r0**2 <= (X-x)**2+(Y-y)**2-r**2
    if not m.sum() > o.sum() > .15*m.sum(): return m, None
    _, l = cv2.connectedComponents(o.astype(np.uint8)); q = l[min(m.shape[0]-1, int(y0*f)), min(m.shape[1]-1, int(x0*f))]; return (l == q if q else o), np.array([x0*f, y0*f])

def _rows(ink):
    """Высота букв: медиана по кускам надписи."""
    _, _, s, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8); h = s[1:, 3]; h = h[h > 5]; return float(np.median(h)) if len(h) else 0.

def find(im, seed, tol=26, limit=None):
    """Пороги поиска рассчитаны на страницу шириной около 1000 px с буквами 12-30 px. Крупный скан ищем на уменьшенной копии.
    Один кадр с крупной надписью (буквы выше 34 px) или сбой поиска - повтор на копии, где буквы обычного размера."""
    f = min(im.shape[:2])/1000; f = f if f >= 1.3 else 1.; err = None
    try: B = _at(im, seed, tol, limit, f); h = _rows(B.ink)/f
    except (ValueError, IndexError, np.linalg.LinAlgError) as e: B, h, err = None, 0., e
    if B is not None and B.box and h <= 34: return B
    try: Q = _at(im, seed, tol, limit, f*(h/23 if h else 1.9))
    except (ValueError, IndexError, np.linalg.LinAlgError): Q = None
    if Q is not None and Q.box: return Q
    if B is None: raise err
    return B

def _at(im, seed, tol, limit, f):
    """Поиск на копии, уменьшенной в f раз; результат - в координатах страницы."""
    if f == 1: return _find(im, seed, tol, limit)
    H, W = im.shape[:2]; B = _find(cv2.resize(im, (round(W/f), round(H/f)), interpolation=cv2.INTER_AREA), (seed[0]/f, seed[1]/f), tol, limit and tuple(v/f for v in limit)); up = lambda m: cv2.resize(m.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) > .5
    near = cv2.dilate(B.ink.astype(np.uint8), np.ones((3, 3), np.uint8)); near = cv2.resize(near, (W, H), interpolation=cv2.INTER_NEAREST) > 0; B.ink = near & (np.abs(im.astype(np.int16)-B.bg.astype(np.int16)).max(2) > 45); B.mask, B.full, B.wall = up(B.mask), up(B.full) | B.ink, up(B.wall); B.center = tuple(v*f for v in B.center); B.oval = None if B.oval is None else np.r_[B.oval[:4]*f, B.oval[4]]; B.box = B.box and tuple(int(v*f) for v in B.box); B.seed = tuple(int(v*f) for v in B.seed); return B

def _find(im, seed, tol=26, limit=None):
    H, W = im.shape[:2]; bg, sd = _bg(im, seed); D = np.abs(im.astype(np.int16)-bg.astype(np.int16)).max(2).astype(np.uint8)
    # точка внутри «О» или «А» не должна поймать дырку буквы: берём ту область фона, которой вокруг больше
    n, l = cv2.connectedComponents((D <= 14).astype(np.uint8), connectivity=4); w = np.s_[max(0, sd[1]-26):sd[1]+27, max(0, sd[0]-26):sd[0]+27]; v = np.bincount(l[w].ravel(), minlength=n); v[0] = 0
    big = np.bincount(l.ravel(), minlength=n); me = big[l[sd[1], sd[0]]]; v[big < 6*me] = 0 if me < 3000 and (big[v > 0] >= 6*me).any() else v[big < 6*me]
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
    for i in got:                                                                 # буквы, дырки в них и серая кайма вокруг - тоже бабл
        full[s[i, 1]:s[i, 1]+s[i, 3], s[i, 0]:s[i, 0]+s[i, 2]] = True; q = np.s_[max(0, s[i, 1]-2):s[i, 1]+s[i, 3]+2, max(0, s[i, 0]-2):s[i, 0]+s[i, 2]+2]; full[q] |= D[q] <= 45
    # мелкие точки и просветы внутри
    inv = ~full; n, q, st, _ = cv2.connectedComponentsWithStats(inv.astype(np.uint8), connectivity=4); lh = np.median(s[got, 3]) if got else 0; full |= np.isin(q, [i for i in range(1, n) if st[i, 0] > 0 and st[i, 1] > 0 and st[i, 0]+st[i, 2] < W and st[i, 1]+st[i, 3] < H and (st[i, 4] < 60 or st[i, 3] < 2.2*lh and st[i, 2] < 9*lh)])      # и буквы, до которых не дотянулась группа
    edge = False
    if box: a, b, c, d = box; fr = np.r_[full[max(0, b-4), a:c], full[min(H-1, d+3), a:c], full[b:d, max(0, a-4)], full[b:d, min(W-1, c+3)]]; edge = fr.mean() < .72      # буквы выходят за ровную область: возможно, градиент
    ref = box or (sd[0]-20, sd[1]-10, sd[0]+20, sd[1]+10); core = _core(full, tc); y, x = np.where(core); bx = (x.min(), y.min(), x.max()+1, y.max()+1)
    if box:                                                                     # точки и чёрточки оригинала, не попавшие в группу букв
        hh = np.median(s[got, 3]); small = np.isin(l, [i for i in range(1, len(s)) if s[i, 3] < 1.3*hh and s[i, 2] < 1.6*hh and s[i, 4] < 1.2*hh*hh and box[0]-2.2*hh < s[i, 0]+s[i, 2]/2 < box[2]+2.2*hh and box[1]-1.2*hh < s[i, 1]+s[i, 3]/2 < box[3]+1.2*hh]); n, q = cv2.connectedComponents(small.astype(np.uint8), connectivity=8)
        hug = cv2.morphologyEx(core.astype(np.uint8), cv2.MORPH_CLOSE, EL(int(.6*hh)+1)) > 0; d = hug & (np.abs(im.astype(int)-bg).max(2) > 45) & ~ink; k = cv2.erode(hug.astype(np.uint8), EL(3)) > 0
        zone = np.zeros((H, W), bool); zone[max(0, int(box[1]-.35*hh)):int(box[3]+.35*hh), max(0, int(box[0]-hh)):int(box[2]+1.2*hh)] = True; m_, q_, s_, _ = cv2.connectedComponentsWithStats((d & k & zone).astype(np.uint8), connectivity=8); ink |= np.isin(q_, [i for i in range(1, m_) if s_[i, 3] < 1.5*hh and s_[i, 2] < 1.2*hh and s_[i, 4] > 5])
        ins = cv2.erode(core.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0; out_ = np.unique(q[small & ~ins]); ink |= small & ~np.isin(q, out_)
    # --- срезан ли бабл
    tw, th = ref[2]-ref[0], ref[3]-ref[1]; peak = None
    def shape(m):
        y, x = np.where(m); b = (x.min(), y.min(), x.max()+1, y.max()+1); return b, m.sum() > .86*cv2.contourArea(cv2.convexHull(np.c_[x, y].astype(np.int32))), [b[0] == 0, b[1] == 0, b[2] == W, b[3] == H]
    huge = core.sum() > 14*max(1, tw*th)+16000; bx, solid, side = shape(core)
    if not huge and sum(side) < 3:                                                # слитные баблы без линии между ними: каждый со своей точкой
        c2, pk = _lobe(core, sd if not solid else tc)
        if pk is not None and (shape(c2)[1] or solid):
            core, peak = c2, pk; bx, solid, side = shape(core); q = ink & core
            if q.any() and q.sum() < .9*ink.sum(): yy, xx = np.where(q); tc = np.array([(xx.min()+xx.max())/2, (yy.min()+yy.max())/2]); ref = (int(xx.min()), int(yy.min()), int(xx.max())+1, int(yy.max())+1)
    parts = _twins(core, full, sd, ink) if peak is None and not huge and sum(side) < 3 else None
    if parts is not None:
        core, parts = parts; bx, solid, side = shape(core); solid = True; q = ink & core
        if q.any(): yy, xx = np.where(q); tc = np.array([(xx.min()+xx.max())/2, (yy.min()+yy.max())/2]); ref = (int(xx.min()), int(yy.min()), int(xx.max())+1, int(yy.max())+1)
    leak = huge or not solid and (any(side) or core.mean() > .12) or sum(side) > 2; rect = False; cut = False; center = oval = None; wall = np.zeros((H, W), bool)      # крупный бабл на весь кадр и бабл, срезанный краем картинки, - не протечка: форма у них цельная
    if not leak:
        area = core.sum()/((bx[2]-bx[0])*(bx[3]-bx[1])); rect = area > .93; e = None if rect else _whole(full, core, tc, ref) if parts is None else parts
        if e is not None: cut = True; oval = e; q = np.array(bx, float); center = np.clip(e[:2], q[:2]+.32*(q[2:]-q[:2]), q[2:]-.32*(q[2:]-q[:2]))      # спрятано больше половины - центр остаётся в видимой части
    elif limit is None:
        cut = True; core, oval, wall = _open_bubble(im, full, tc, ref); center = oval[:2]
    seen = None if rect or limit is not None else _gutter(full, core, tc, ref)
    if seen is not None: core = seen; cut = False; oval = None; center = None
    if center is None: center = _middle(core)
    if not leak and not cut and peak is not None: center = .3*center+.7*peak           # у слипшегося бабла середина - самое просторное место своей половины
    return Bubble(mask=core, full=full, center=tuple(map(float, center)), ink=ink, bg=bg, cut=cut, leak=leak, box=box, rect=rect, wall=wall, seed=sd, edge=edge, oval=oval)

def _gutter(full, core, tc, ref):
    """Бабл слился с белым полем между панелями: глаз видит его только до линии панели. -> видимая часть или None, если поля рядом нет.
    С рамкой не путать: за рамкой бабл спрятан и достраивается овалом."""
    H, W = full.shape; Y, X = np.mgrid[:H, :W]; keep = np.ones((H, W), bool); y, x = np.where(core); far = max(170, .65*max(np.ptp(x), np.ptp(y))); y0, x0, y1, x1 = y.min(), x.min(), y.max(), x.max(); hit = False
    for nx, ny, z, n in _panel_lines(~full, tc, ref, far):
        d0 = tc[0]*nx+tc[1]*ny-z; r = .5*abs(ny)*(ref[2]-ref[0])+.5*abs(nx)*(ref[3]-ref[1])+60; t = np.arange(-1.6*r, 1.6*r); px, py = tc[0]-(tc[0]*nx+tc[1]*ny-z)*nx-ny*t, tc[1]-(tc[0]*nx+tc[1]*ny-z)*ny+nx*t
        def at(o):
            u, v = np.round(px+o*nx).astype(int), np.round(py+o*ny).astype(int); ok = (u >= 0) & (u < W) & (v >= 0) & (v < H); return np.where(ok, full[np.clip(v, 0, H-1), np.clip(u, 0, W-1)], False), ok
        (out, k), (inn, k2), (mid, _) = at(5), at(-5), at(0); k &= k2
        if k.sum() < 40: continue
        near = k & (np.abs(t) < r); side = k & ~inn                          # side - по эту сторону линии рисунок: там линия и видна
        if side.sum() < 12 or out[side].mean() < .78 or not (inn & out & mid & near).any(): continue
        s = X*nx+Y*ny-z
        if max(u*nx+v*ny for u in (ref[0], ref[2]) for v in (ref[1], ref[3]))-z > 6: continue      # буквы заходят за линию: там не поле, а продолжение текста
        if (s[core] > 2).sum() < 25: continue                                     # бабл до линии не достаёт
        keep &= s <= 0; hit = True
    m = core & keep
    if not hit or m.sum() < .3*core.sum(): return None
    n, l = cv2.connectedComponents(m.astype(np.uint8)); y, x = np.where(m); j = ((x-tc[0])**2+(y-tc[1])**2).argmin(); return l == l[y[j], x[j]]

def _halves(z, V, i):
    """Какие точки z - у овала i: граница двух слитых овалов - прямая через точки, где они пересекаются."""
    D = np.array([_super(z, v) for v in V]); own = np.ones(len(z), bool); cx, cy, a, b, p = V[i]; t = np.linspace(0, 2*np.pi, 721); c, s = np.cos(t), np.sin(t)
    ring = np.c_[cx+a*np.sign(c)*np.abs(c)**(2/p), cy+b*np.sign(s)*np.abs(s)**(2/p)]
    for j, v in enumerate(V):
        if j == i: continue
        f = _super(ring, v) < 1; k = np.where(f[1:] != f[:-1])[0]
        if len(k) == 2:
            A, B = ring[k]; n = np.array([-(B-A)[1], (B-A)[0]]); own &= (z-A)@n*np.sign((V[i][:2]-A)@n) > 0
        else: own &= D[i] <= D[j]
    return own

def _twins(core, full, sd, ink):
    """Слитные баблы без перешейка: на стыке двух овалов контур ломается острым углом внутрь. Делим контур по углам, у каждого куска свой овал.
    -> тело и овал того, где точка sd, или None."""
    C = max(cv2.findContours(np.pad(core, 1).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0]-1; N = len(C); C = C.astype(np.int32); h = np.sort(cv2.convexHull(C, returnPoints=False).ravel())[::-1]; w = C.max(0)-C.min(0)+1.; P = C.astype(float); H, W = core.shape
    if N < 80 or len(h) < 4: return None
    try: F = cv2.convexityDefects(C.reshape(-1, 1, 2), np.ascontiguousarray(h).reshape(-1, 1).astype(np.int32)).reshape(-1, 4)
    except (cv2.error, AttributeError): return None
    m = max(5, int(.025*N)); cusp = []; hid = np.zeros(N, bool)
    for a, b, f, dp in F:
        if dp/256 < .1*w.min(): continue
        u, v = P[(f-m) % N]-P[f], P[(f+m) % N]-P[f]
        if u@v/max(1e-6, np.hypot(*u)*np.hypot(*v)) > -.87: cusp.append(int(f))      # угол острее 150 градусов
    if not cusp: return None
    E = np.sort(h)
    for a, b in zip(E, np.roll(E, -1)):                                          # прямые срезы - не контур
        n = np.hypot(*(P[b]-P[a])); j = np.arange(a, b+1 if b > a else b+N+1) % N
        if n > .3*w.min() and np.abs((P[j]-P[a])@np.array([-(P[b]-P[a])[1], (P[b]-P[a])[0]])/n).max() < 2+.006*w.min(): hid[j] = True
    q = np.sort(cusp); brk = np.zeros(N, bool); brk[q] = True; real = ~hid & (T._dt(full)[np.clip(C[:, 1], 0, H-1), np.clip(C[:, 0], 0, W-1)] < 2.6); seg = np.zeros(N, int); k = 1; st = int(q[0])
    for t in range(N):                                                            # куски контура между углами и срезами
        i = (st+t) % N
        if brk[i] or hid[i] and not hid[i-1]: k += 1
        seg[i] = 0 if hid[i] else k
    S = [P[(seg == i) & real] for i in np.unique(seg) if i and ((seg == i) & real).sum() > .1*N]
    if len(S) < 2: return None
    V = []
    for g in S:
        a, b = g.min(0), g.max(0); V.append(_solve(g, P[:0], P[:0], (a+b)/2, np.array([*(a+b)/2, *np.maximum((b-a)/2, .25*w)]), .5))
    y, x = np.where(ink & core); q = np.c_[x, y][::max(1, len(x)//400)].astype(float); D = np.array([_super(q, v) for v in V]).argmin(0) if len(q) else np.zeros(0, int)      # буквы принадлежат ближайшему овалу и лежат внутри него
    V = [_solve(g, q[D == j], P[:0], v[:2], v, .5) if (D == j).sum() > 3 else v for j, (g, v) in enumerate(zip(S, V))]
    r = [_super(np.array([sd], float), v)[0] for v in V]; i = int(np.argmin(r)); Y, X = np.where(core); z = np.c_[X, Y].astype(float); g = P[hid]
    if len(g):                                                                    # срез панели тоже внутри овала: каждому - свой участок среза, кроме спорного у стыка
        V0 = V
        for _ in range(3):
            d = np.array([_super(g, v) for v in V]); n = []
            for j, v in enumerate(V0):
                k = _halves(g, V, j) & (np.delete(d, j, 0).min(0)-d[j] > .3); u = v
                if k.any():
                    u = _solve(S[j], np.r_[q[D == j], g[k][::max(1, int(k.sum())//60)]], P[:0], v[:2], v, .5)
                    if np.percentile(np.abs(_super(S[j], u)-1), 80) > .08: u = v
                n.append(u)
            V = n
    o = np.zeros_like(core); o[Y, X] = _halves(z, V, i)
    if r[i] > 1.02 or not .15 < o.sum()/core.sum() < .85 or np.percentile(np.abs(_super(S[i], V[i])-1), 80) > .08: return None
    o = _core(o, sd, .2); return o, V[i]

def _middle(m):
    """Середина целого бабла: центр тяжести тела, чуть притянутый к самому просторному месту."""
    d = T._dt(m); y, x = np.where(m); w = d[y, x]; a = np.array([x.mean(), y.mean()]); b = np.array([(x*w).sum(), (y*w).sum()])/w.sum(); return (a+b)/2

# ---------- бабл у края панели ----------
def _super(q, v):
    """Радиус точек q относительно овала v = (cx, cy, a, b, p): 1 - на контуре, меньше - внутри."""
    return (np.abs((q[:, 0]-v[0])/v[2])**v[4]+np.abs((q[:, 1]-v[1])/v[3])**v[4])**(1/v[4])

def _solve(P, I, O, tc, s0, loose=.3):
    """Целый овал по видимой части контура. P - точки контура; I - точки среза, они внутри овала; O - рисунок, он снаружи.
    Место английского текста - слабая подсказка: она решает, только если контура видно мало."""
    m = max(8., min(s0[2], s0[3])); n = max(1, len(P)); some = lambda q, k: q[::max(1, len(q)//k)] if len(q) else q; P, I, O = some(P, 160), some(I, 60), some(O, 90)
    def f(v):
        k = min(v[2], v[3]); e = (_super(P, v)-1)*k/m/.02; r = [np.sqrt(2*(np.sqrt(1+e*e)-1))*np.sqrt(14/max(1, len(P)))]
        if len(I): r.append(np.maximum(0, _super(I, v)-1)*k/m/.015*np.sqrt(8/len(I)))
        if len(O): r.append(np.maximum(0, 1-_super(O, v))*k/m/.03*np.sqrt(14/len(O)))
        r.append(np.array([(v[0]-tc[0])/s0[2]/loose, (v[1]-tc[1])/s0[3]/loose, np.log(v[2]/s0[2])/.35, np.log(v[3]/s0[3])/.35, np.log(v[2]/v[3]/1.4)/.9, (v[4]-2.25)/.22])); return np.concatenate(r)
    q = np.array([*s0[:4], 2.25]); lo = [-1e4, -1e4, 8, 8, 1.9]; hi = [1e4, 1e4, 3e3, 3e3, 3.2]; return least_squares(f, np.clip(q, np.array(lo)+1e-3, np.array(hi)-1e-3), bounds=(lo, hi), x_scale=[m, m, m, m, 1]).x


def _whole(full, core, tc, ref):
    """Бабл с видимым контуром: чем он срезан (панель, край картинки, соседний бабл, голова героя) и каким был целиком.
    У овала нет длинных прямых и вмятин. Длинное ребро выпуклой оболочки - срез, что бы его ни сделало. -> овал или None, если бабл целый."""
    H, W = core.shape; C = max(cv2.findContours(np.pad(core, 1).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0]-1; N = len(C); h = np.sort(cv2.convexHull(C.astype(np.int32), returnPoints=False).ravel())
    if len(h) < 4: return None
    x0, y0 = C.min(0); x1, y1 = C.max(0); w = np.array([x1-x0+1, y1-y0+1], float); hid = np.zeros(N, bool); chords = []; P = C.astype(float); E = [(h[i], h[(i+1) % len(h)]) for i in range(len(h))]
    near = 1.5+.004*w.min(); i = 0
    for a, b in E:                                                                # соседние рёбра почти одной прямой - один срез
        if chords and a == chords[-1][1]:
            u = P[a]-P[chords[-1][0]]; v = P[b]-P[a]; q = P[b]-P[chords[-1][0]]; n = np.hypot(*q)
            if n > 0 and abs(q[0]*u[1]-q[1]*u[0])/n < near and u@v > 0: chords[-1] = (chords[-1][0], b); continue
        chords.append((a, b))
    cuts = []
    for a, b in chords:
        d = P[b]-P[a]; n = np.hypot(*d)
        if n < 1: continue
        ext = 1/np.sqrt(((d/n/w)**2).sum()); j = np.arange(a, b+1 if b > a else b+N+1) % N; dent = np.abs((P[j]-P[a])@np.array([-d[1], d[0]])/n).max()
        edge = min(P[a][0], P[b][0]) >= W-2 or max(P[a][0], P[b][0]) <= 1 or min(P[a][1], P[b][1]) >= H-2 or max(P[a][1], P[b][1]) <= 1
        if n > .34*ext or edge and n > .15*ext or dent > .06*w.min() and n > .16*ext: hid[j] = True; cuts.append(j)
    if not cuts: return None
    y, x = np.clip(C[:, 1], 0, H-1), np.clip(C[:, 0], 0, W-1); real = ~hid & (T._dt(full)[y, x] < 2.6) & (x > 1) & (y > 1) & (x < W-2) & (y < H-2)      # где отрезан хвостик или скруглён угол, контура нет
    if x0 == 0 or y0 == 0 or x1 == W-1 or y1 == H-1:                              # бабл вытек в поле: за краем панели контура нет, там только поле
        for nx, ny, z, n in _panel_lines(~full, tc, ref, max(170, .65*w.max())):
            if n > .25*w.min(): u = P[:, 0]*nx+P[:, 1]*ny-z < -3; real &= u; hid &= u
    if real.sum() < .2*N: return None
    s0 = np.array([(x0+x1)/2, (y0+y1)/2, w[0]/2, w[1]/2]); v = _solve(P[real], P[hid], np.zeros((0, 2)), tc, s0)
    r = np.abs(_super(P[real], v)-1)*min(v[2], v[3])
    if np.percentile(r, 80) > .07*min(v[2], v[3]): return None                  # форма не овал: достраивать нечего
    k = np.array([v[0]-v[2], v[1]-v[3], v[0]+v[2], v[1]+v[3]])-[x0, y0, x1, y1]; out = max(-k[0]/w[0], -k[1]/w[1], k[2]/w[0], k[3]/w[1]); return v if out > .035 else None

def divide(L):
    """Несколько отдельных реплик в одном бабле: у каждой своя часть (что ближе к её старым буквам) и своё место, как в оригинале. Середина бабла у них общая, ставить по ней нельзя."""
    box = lambda B: np.array(B.box, float); apart = lambda a, b: a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1]; done = set()
    for i, A in enumerate(L):
        if i in done or A.box is None: continue
        G = [i]+[j for j, B in enumerate(L) if j != i and j not in done and B.box is not None and B.mask.shape == A.mask.shape and (A.mask & B.mask).sum() > .6*min(A.mask.sum(), B.mask.sum())]
        if len(G) < 2 or not all(apart(box(L[a]), box(L[b])) for a in G for b in G if a < b): continue
        done |= set(G); m = np.any([L[g].mask for g in G], 0); Y, X = np.mgrid[:m.shape[0], :m.shape[1]]
        D = np.stack([np.hypot(np.maximum(0, np.maximum(b[0]-X, X-b[2])), np.maximum(0, np.maximum(b[1]-Y, Y-b[3]))) for b in (box(L[g]) for g in G)]); w = D.argmin(0)
        for n, g in enumerate(G): B = L[g]; b = box(B); B.mask = m & (w == n); B.center = ((b[0]+b[2])/2, (b[1]+b[3])/2); B.cut = False; B.oval = None; B.rect = False

def _rays(full, c, n=180, far=420):
    """Расстояние от центра до первого не-бабла по кругу."""
    a = np.linspace(0, 2*np.pi, n, endpoint=False); r = np.arange(2, far, 1.); X = np.round(c[0]+np.cos(a)[:, None]*r).astype(int); Y = np.round(c[1]+np.sin(a)[:, None]*r).astype(int); H, W = full.shape; ok = (X >= 0) & (X < W) & (Y >= 0) & (Y < H); v = np.where(ok, full[np.clip(Y, 0, H-1), np.clip(X, 0, W-1)], True); hit = ~v; d = np.where(hit.any(1), r[hit.argmax(1)], np.inf); return a, d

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
    tw, th = (ref[2]-ref[0])/2, (ref[3]-ref[1])/2; s0 = np.array([tc[0], tc[1], tw*1.45+14, th*1.6+16]); rr = 1/np.sqrt((np.cos(a)/(tw*1.41+44))**2+(np.sin(a)/(th*1.41+44))**2); D = T._dt(full)-T._dt(~full); best = None
    lined = lambda q: np.any([np.abs(q[:, 0]*nx+q[:, 1]*ny-z) < 3 for nx, ny, z, _ in L], 0) if L else np.zeros(len(q), bool); ang = np.linspace(0, 2*np.pi, 180, endpoint=False)
    for far in (1.35, 1.8, 2.4):                                                  # текст мог стоять не по центру: дальний край бабла ищем в несколько заходов
        near = fin & (d < far*rr) & ~on; C = P[near]; O = P[fin & ~near & ~on]
        if len(C) < 12: continue
        e = _solve(C, C[:0], O, tc, s0)
        for _ in range(3):                                                        # выбросы: чужие баблы, выступы рисунка
            k = np.abs(_super(C, e)-1)*min(e[2], e[3]) < max(6, .07*min(e[2], e[3]))
            if 12 <= k.sum() < len(C): C = C[k]; e = _solve(C, C[:0], O, tc, e)
        c_, s_ = np.cos(ang), np.sin(ang); q = np.c_[e[0]+e[2]*np.sign(c_)*np.abs(c_)**(2/e[4]), e[1]+e[3]*np.sign(s_)*np.abs(s_)**(2/e[4])]; ins = (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H); z = np.where(ins, D[np.clip(q[:, 1], 0, H-1).astype(int), np.clip(q[:, 0], 0, W-1).astype(int)], 99); t = max(4, .035*min(e[2], e[3])); sc = (np.abs(z) < t)[~lined(q)].sum()-.8*((z < -t) & ~lined(q)).sum()      # сколько овала совпало с настоящим контуром
        if best is None or sc > best[0]+4: best = sc, e, C
    if best is None: e, C = np.array([tc[0], tc[1], tw*1.35+10, th*1.5+12, 2.2]), P[:0]      # контура нет вовсе: место оригинальных букв
    else: _, e, C = best
    Y, X = np.mgrid[:H, :W]; ov = (np.abs((X-e[0])/e[2])**e[4]+np.abs((Y-e[1])/e[3])**e[4]) <= 1.0; m = full & ov; wall = np.zeros((H, W), bool)
    for nx, ny, q, n in L:                                                        # за краем панели бабла не видно: писать можно до края, но не дальше
        s = C[:, 0]*nx+C[:, 1]*ny-q if len(C) else np.zeros(1)
        if (s > 5).sum() < 4 and abs(e[0]*nx+e[1]*ny-q) > 4 and ref[0]*nx+tc[1]*ny-q < 8 and ref[2]*nx+tc[1]*ny-q < 8+.02*W: wall |= (X*nx+Y*ny-q) > .1*hh
    n, l = cv2.connectedComponents(m.astype(np.uint8)); c = m[int(np.clip(e[1], 0, H-1)), int(np.clip(e[0], 0, W-1))]; y, x = np.where(m); j = ((x-tc[0])**2+(y-tc[1])**2).argmin(); return l == l[y[j], x[j]], e, wall

# ---------- разметка текста ----------
class Font:
    """Обычный, *жирный наклонный* и ~наклонный~ в одной реплике. Ширины считаются один раз при высоте буквы 100.
    k - высота строки этого письма в заглавных оригинала, step - шаг строк (None - как в оригинале), vert - столбцы сверху вниз."""
    REF = 100
    def __init__(self, name, wide=1., slant=0., vert=False):
        self.name, self.wide, self.slant, self.vert = name, wide, slant, vert; n = name.split(':'); w = float(n[1]) if len(n) > 1 and n[1].replace('.', '').isdigit() else 515 if n[0] == 'hand' else 400
        self.bold = name if '/' in name or name.endswith('.ttf') else ':'.join([n[0], str(int(min(800, max(740, w+210) if n[0] == 'hand' else 700 if w < 560 else 900)))]+n[2:]); self.fs = {}
        self.rtl = L_.rtl(T.LANG); self.plain = L_.upright(T.LANG); self.ref, self.k, self.step = L_.ref(T.LANG)
    def get(self, b, sz):
        k = (b, sz)
        if k not in self.fs:
            try: self.fs[k] = T._font(self.bold if b else self.name, sz)
            except Exception: self.fs[k] = T._font(self.name, sz)
        return self.fs[k]
    def size(self, cap, ss):
        if not hasattr(self, 'em'):
            q = self.get(False, 1000).pick(self.ref).getbbox(self.ref, anchor='ls'); self.em = -q[1]/1000; self.low = 0.
            if self.ref not in 'НH': self.em = (q[3]-q[1])/1000; self.low = q[3]/1000       # иероглиф и слог стоят чуть ниже линии строки
        return int(round(cap*ss/self.em))
    def tilt(self, b, i): return 0. if self.plain and not self.slant else self.slant+(max(0., .2-self.slant) if i else 0)
    def width(self, runs):
        """Ширина строки (у столбца - высота) в высотах заглавной буквы."""
        sz = self.size(self.REF, 1)
        if self.vert: return sum(n for t, b, i in runs for *_, n in stack(t, self.get(b, sz), sz))/self.REF
        return sum(self.get(b, sz).getlength(t, self.rtl) for t, b, i in runs)*self.wide/self.REF

WIDE = {**{chr(c): chr(c+0xfee0) for c in range(0x21, 0x7f)}, ' ': '\u3000'}
def stack(s, fs, sz):
    """Строка столбцом: [(вид, текст, длина)]. v - знак стоя, h - два-три знака в одной клетке (!?, 25), r - повёрнутая латиница и тире."""
    o = []
    for m in re.finditer(r'[!?\uff01\uff1f]{2,3}|(?<![0-9])[0-9]{1,3}(?![0-9A-Za-z])|[A-Za-z0-9\u00c0-\u024f][A-Za-z0-9\u00c0-\u024f .,\'-]*[A-Za-z0-9\u00c0-\u024f]|\u2026+|\u2025+|\u2014+|\u2015+|\u2500+|[-\u2013]|.', s):
        t = m[0]
        if len(t) > 1 and re.match('[!?\uff01\uff1f]', t): o.append(('h', ''.join('!' if c in '!\uff01' else '?' for c in t), sz))
        elif t.isdigit(): o.append(('h' if len(t) > 1 else 'v', t if len(t) > 1 else WIDE[t], sz))
        elif t[0] in '\u2026\u2025\u2014\u2015\u2500\u2013-' or len(t) > 1: o.append(('r', t, sum(f.getlength(q) for f, q, _ in fs.runs(t))))
        elif t == ' ': o.append(('v', t, sz*.5))
        else: o.append(('v', WIDE.get(t, t), sz))
    return o

def column(im, x, y, s, fs, sz):
    """Нарисовать столбец: x - ось, y - верх."""
    for kind, t, n in stack(s, fs, sz):
        if kind == 'v': _cell(im, x, y+(n-sz)/2, t, fs.pick(t), sz) if t.strip() else None
        else:
            w = sum(f.getlength(q) for f, q, _ in fs.runs(t)); a = Image.new('L', (int(w+sz), int(2*sz))); q = ImageDraw.Draw(a); u = sz/2
            for f, g, _ in fs.runs(t): q.text((u, 1.38*sz), g, font=f, fill=255, anchor='ls'); u += f.getlength(g)
            if kind == 'h': a = a.resize((max(1, int(a.width*min(1., .94*sz/w))), a.height), Image.LANCZOS); X, Y = x-a.width/2, y+n/2-a.height/2
            else: a = a.rotate(-90, expand=True, resample=Image.BICUBIC); X, Y = x-a.width/2, y+n/2-a.height/2
            im.paste(255, (int(round(X)), int(round(Y))), a)
        y += n

def _cell(im, x, y, t, f, sz):
    """Один знак в квадратной клетке (x - ось, y - верх). Кана с чертой, скобки и точки берут вертикальную форму шрифта."""
    a = Image.new('L', (3*sz, 3*sz)); d = ImageDraw.Draw(a)
    if features.check('raqm'): d.text((1.5*sz, sz), t, font=f, fill=255, direction='ttb', anchor='mt')
    else: d.text((sz, 1.88*sz), t, font=f, fill=255, anchor='ls')
    im.paste(255, (int(round(x-1.5*sz)), int(round(y-sz))), a)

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
    words = [q for w in words for q in _split(w)] if not br else [[(t.replace('\u200b', '').replace('\u00ad', ''), *q) for t, *q in w] for w in words]
    out = []; mp = {}                                                             # длинное слово с дефисом можно рвать по дефису
    for k, w in enumerate(words):
        s = ''.join(x[0] for x in w if isinstance(x, tuple)); m = re.fullmatch(r'(\w{4,}-)(\w{4,}\W*)', s); mp[k] = len(out)
        if m and len(w) == 1 and not br: out += [[(m[1], *w[0][1:])], [(m[2], *w[0][1:])]]; out[-1].append('glue')
        else: out.append(w)
    return out, br

def _split(w):
    """Язык без пробелов, мягкий перенос: слово -> куски, которые можно разнести по строкам. Метки куска: 'glue' - пишется слитно с предыдущим,
    'shy' - в конце строки получает дефис, число - цена переноса после него."""
    s = ''.join(q[0] for q in w); c = sorted(L_.cuts(s, T.LANG).items())
    if not c: return [w]
    o = []; e = [0]+[k for k, _ in c if 0 < k < len(s)]+[len(s)]; cost = dict(c)
    for a, b in zip(e, e[1:]):
        z = []; k = 0
        for t, *st in w:
            u = t[max(0, a-k):max(0, b-k)].replace('\u200b', '').replace('\u00ad', ''); k += len(t)
            if u: z.append((u, *st))
        if not z: continue
        if s[b-1] == '\u00ad': z.append('shy')
        if b < len(s): z.append(float(cost[b]))
        if o: z.append('glue')
        o.append(z)
    return o

def line(words):
    """Слова -> куски строки с пробелами; пробел получает стиль соседа слева."""
    o = []; shy = bool(words) and 'shy' in words[-1]
    for w in words:
        g = w[-1] == 'glue'; w = [q for q in w if isinstance(q, tuple)]
        if o and not g: o.append((' ', *o[-1][1:]))
        o += w
    r = []
    for t, b, i in o:
        if r and r[-1][1:] == (b, i): r[-1] = (r[-1][0]+t, b, i)
        else: r.append((t, b, i))
    if shy and r: r[-1] = (r[-1][0]+'-', *r[-1][1:])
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

def _breaks(P, words=()):
    """Цена переноса после каждого слова: не рвать предлог со словом, лучше после знака препинания."""
    n = len(P); q = np.zeros(n); GLUE, PRON, ENCL = (d.get(T.LANG, ()) for d in (L_.GLUE, L_.PRON, L_.ENCL))
    for i in range(n-1):
        a = P[i].lower(); b = re.sub(r'\W', '', P[i+1].lower()); w = re.sub(r'^\W+', '', a); cost = next((z for z in words[i] if isinstance(z, float)), None) if words else None
        if cost is not None:                                                      # перенос внутри слитного письма: цену знает язык
            q[i] += .12+cost-(.4 if re.search('[\u3002\uff01\uff1f\u2026!?]$', a) else .2 if re.search('[\u3001\uff0c]$', a) else 0); continue
        if w in GLUE: q[i] += .8
        elif w in PRON: q[i] += .1
        if b in ENCL: q[i] += .7
        if re.search(r'[.!?\u2026\u061f\u0964]$', a): q[i] -= .1
        elif re.search(r'[,:;\u060c\u061b]$', a): q[i] -= .06
        elif i and re.search(r'[,.!?:;\u2026\u061f\u060c]$', P[i-1]): q[i] += .22+(.5 if len(w) < 3 else 0)               # одно слово после знака повисает в конце строки
        if P[i+1] in ('-', '\u2013', '\u2014'): q[i] += .4                         # тире не начинает строку
    return q

def layouts(words, br, F, B, cap, lead):
    """Лучшие разбивки: контур строк повторяет контур бабла (уменьшенная копия его формы), а не просто влезает."""
    flat = B.rect or F.vert; n = len(words); P = [plain([w]) for w in words]; ref = lambda a, b: F.width(line(words[a:b]))*cap
    if br:
        e = sorted({0, *br, n}); G = [(a, b) for a, b in zip(e, e[1:])]; mx = (B.ch[0]+B.ch[1]).max()-2*B.air if not B.cut and not F.vert else 1e9; out = [([words[a:b] for a, b in G], 0.)]
        if any(b-a > 1 and ref(a, b) > mx for a, b in G):                          # заданная строка не влезает ни на какой высоте: делится по словам на равные части
            H_ = []
            for a, b in G:
                m = max(1, math.ceil(ref(a, b)/max(1, .9*mx))) if ref(a, b) > mx else 1; c = [a]
                for j in range(1, m):
                    z = [i for i in range(c[-1]+1, b) if words[i][-1] != 'glue']
                    if z: c.append(min(z, key=lambda i: abs(ref(a, i)-ref(a, b)*j/m)))
                H_ += list(zip(c, c[1:]+[b]))
            out.append(([words[a:b] for a, b in H_], .3))
        return out
    wd = np.array([ref(i, i+1) for i in range(n)]); sp = F.width([(' ', False, False)])*cap; glue = np.array([w[-1] == 'glue' for w in words]); cs = np.r_[0, np.cumsum(wd+np.where(glue, 0, sp))]; W = lambda a, b: cs[b]-cs[a]-(0 if glue[a] else sp)
    L, R = B.ch; H = len(L); ys = np.where((L+R) > 0)[0]; cy = B.center[1]; top, bot = cy-ys.min(), ys.max()-cy; half = max(8., min(top, bot) if not B.cut else (top+bot)/2); q = _breaks(P, words); total = cs[n]-sp; air = B.air; out = {}
    room = lambda y: 2*min(np.interp(np.clip(y+d, 0, H-1), np.arange(H), L) for d in (-cap/2, cap/2)) if B.rect else float(np.min([np.interp(np.clip(y+d, 0, H-1), np.arange(H), L+R) for d in (-cap/2, cap/2)]))
    form, wide = room, (L+R).max()                                                # у срезанного бабла строки повторяют форму целого овала, а не видимого куска
    if B.cut and B.oval is not None: half = min(B.oval[3], 1.15*half); wide = 2*B.oval[2]; form = lambda y: wide*max(0., 1-min(1., abs(y-cy)/B.oval[3])**B.oval[4])**(1/B.oval[4])
    for m in range(1, min(n, 11)+1):
        if (m-1)*lead+cap > 2*half+2: break
        off = (np.arange(m)-(m-1)/2)*lead; c = np.array([room(cy+o) for o in off])-2*air; s = min(1., (m*lead/2+.42*lead)/half); g = np.array([form(cy+o/s) for o in off])       # g - та же форма, сжатая до высоты блока
        if c.min() <= cap: continue
        g = np.maximum(g, .25*g.max()); g = g/g.max(); g = np.ones(m) if flat else g
        for t in np.linspace(.86, 1.5, 9)*total/g.sum():
            tg = t*g; INF = 1e9; C = np.full((m+1, n+1), INF); K = np.zeros((m+1, n+1), int); C[0, 0] = 0
            for i in range(m):
                for b in range(i+1, n-(m-i-1)+1):
                    for a in range(b-1, i-1, -1):
                        w = W(a, b)
                        if w > 1.02*c[i] and b-a > 1 or w > c[i]+1.4*air: break
                        if C[i, a] >= INF: continue
                        d = (w-tg[i])/tg[i]; v = C[i, a]+(1.25 if d > 0 else 1.)*d*d+(q[b-1]*.75 if b < n else 0)+(max(0, w-c[i])/cap)*.6
                        if v < C[i+1, b]: C[i+1, b] = v; K[i+1, b] = a
            if C[m, n] >= INF: continue
            e = [n]
            for i in range(m, 0, -1): e.append(K[i, e[-1]])
            e = tuple(e[::-1]); out[e] = 0
    res = []
    for e in out:
        w = np.array([W(a, b) for a, b in zip(e, e[1:])]); m = len(w); off = (np.arange(m)-(m-1)/2)*lead; s = min(1., (m*lead/2+.42*lead)/half); g = np.array([form(cy+o/s) for o in off]); c = np.array([room(cy+o) for o in off]); g = np.ones(m) if flat else np.maximum(g, .25*g.max())
        k = (w*g).sum()/(g*g).sum(); shape = np.sqrt((((w-k*g)/(k*g.max()))**2).mean())                                # расхождение с формой бабла
        saw = sum(max(0, min(w[:i].max(), w[i+1:].max())-w[i]-.05*w.max()) for i in range(1, m-1))/w.max()          # ёлочка
        bh = (m-1)*lead+cap; bal = abs(np.log(((w.max()+cap)/(bh+cap))/(1.25*wide/(2*half))))                          # пропорции блока - как у бабла: в широком меньше строк, в круглом больше
        lone = (m > 1)*(max(0, .45-w[-1]/w.max())*2.2+max(0, .5-w[0]/w.max())*2.4); short = sum(1 for a, b in zip(e, e[1:]) if b-a == 1 and len(P[a].strip('.,!?\u2026-')) < 3)*(m > 1)*.45
        tri = (m > 2)*1.1*max(0, abs(w[0]-w[-1])/w.max()-.22-abs(g[0]-g[-1])/g.max())                              # блок не растёт треугольником
        res.append(([words[a:b] for a, b in zip(e, e[1:])], 2.4*shape+2.6*saw+.75*max(0, bal-.12)+sum(q[b-1] for b in e[1:-1])*.75+lone+short+tri+.05*m+.5*max(0, 2.2*air-(c-w).min())/cap))
    if not res: res = [([words], 9.)]
    return sorted(res, key=lambda r: r[1])[:12]

def _even(B, c, r):
    """Срезанный бабл: центр у целого овала, но к срезу текст не прижимаем - меньший зазор не меньше половины большего. r - полуразмеры блока."""
    c = c.copy(); H, W = B.dt.shape; m = B.dt > 0
    for ax in (1, 0):
        x, y = int(np.clip(c[0], 0, W-1)), int(np.clip(c[1], 0, H-1)); v = m[:, x] if ax else m[y]; k = y if ax else x
        if not v[k]: continue
        a = np.where(~v[:k])[0]; b = np.where(~v[k:])[0]; a = a[-1]+1 if len(a) else 0; b = k+b[0] if len(b) else len(v); g, h = c[ax]-r[ax]-a, b-c[ax]-r[ax]
        if g+h > 0 and min(g, h) < (g+h)/3: c[ax] += (g+h)/3-g if g < h else h-(g+h)/3
    return c

def _tilted(B, x, y, r):
    """Штраф, если пустоты над блоком и под ним заметно разные."""
    if B.rect: return 0.
    H, W = B.dt.shape; v = B.dt[:, int(np.clip(x, 0, W-1))] > 0; k = int(np.clip(y, 0, H-1)); a = np.where(~v[:k])[0]; b = np.where(~v[k:])[0]; a = a[-1]+1 if len(a) else 0; b = k+b[0] if len(b) else H; return 1.3*max(0., abs((y-a)-(b-y))/max(1, b-a)-.12) if b-a > 2*r else 0.

def _spot(L, F, B, cap, lead, need, allow=1.):
    """Место блока: ровно в центре; сдвиг - только если букве не хватает воздуха, и ровно на столько."""
    pts = []; m = len(L); dt = B.dt; far = max(F.width(line(w)) for w in L)*cap/2 if F.vert else 0
    for i, ws in enumerate(L):
        r = line(ws); w = F.width(r)*cap/2; h = _hang(plain(ws), F, cap) if not F.vert else w-far; y = (i-(m-1)/2)*lead; k = max(3, int(w/5)); xs = np.linspace(h-w, h+w, k); pts += [np.c_[xs, np.full(k, y-cap/2)], np.c_[xs, np.full(k, y+cap/2)], [[h-w, y], [h+w, y]]]
    pts = np.vstack(pts); H, W = dt.shape; c0 = np.array(B.center)
    if B.cut and not B.rect: c0 = _even(B, c0, np.ptp(pts, 0)/2)
    c = c0.copy(); step = 3.; R = 18.; best = None
    while step >= .5:
        o = np.arange(-R, R+.1, step); ox, oy = [v.ravel() for v in np.meshgrid(o, o)]; ox = ox+c[0]; oy = oy+c[1]; X = np.round(pts[:, :1]+ox).astype(int); Y = np.round(pts[:, 1:]+oy).astype(int); ok = (X >= 0) & (X < W) & (Y >= 0) & (Y < H)
        g = np.where(ok, dt[np.clip(Y, 0, H-1), np.clip(X, 0, W-1)], 0).min(0); v = 3*np.minimum(g, need)-np.hypot(ox-c0[0], oy-c0[1])*allow; j = int(v.argmax()); best = (float(g[j]), float(ox[j]), float(oy[j])); c = np.array(best[1:]); R = step; step /= 2
    return best

def _hang(s, F, cap):
    """Точки и тире по краям строки почти не имеют веса: по центру стоят буквы."""
    if F.vert or T.LANG in L_.CJK: return .22*F.k*cap*(s[-1] in '\u3001\u3002\uff0c\uff0e') if not F.vert else 0.
    a = re.match(r'[.\u2026\u00ab"\-\u201e\u201c\u00bf\u00a1]*', s).group(); b = re.search(r'[.,:;\u2026\u00bb"\-\u201d\u201c\u060c]*$', s).group()
    return float(np.clip(.25*(F.width([(b, False, False)])-F.width([(a, False, False)]))*cap*(-1 if F.rtl else 1), -2.5, 2.5)) if a != s else 0.

def fit(text, B, F, cap, lead):
    """-> dict: разбивка, место, зазор, оценка. cap - высота заглавной в px, lead - шаг строк в px."""
    words, br = text; res = []
    for L, q in layouts(words, br, F, B, cap, lead):
        g, x, y = _spot(L, F, B, cap, lead, B.need); res.append((q+1.1*max(0, B.need-g)/cap+.05*np.hypot(x-B.center[0], y-B.center[1])/cap+_tilted(B, x, y, ((len(L)-1)*lead+cap)/2), g, x, y, L))
        if len(res) > 7: break
    q, g, x, y, L = min(res, key=lambda r: r[0]); return dict(q=q, gap=g, x=x, y=y, lines=L, cap=cap, lead=lead, ok=g >= .72*B.need)

def prepare(B, cap, air, orig=None):
    """Нужный воздух: air высот буквы, но не больше, чем оставил художник."""
    m = B.mask & ~B.wall; m = m if m.any() else B.mask; B.dt = T._dt(m); B.ch = _chords(m, B.center); B.need = max(.5*cap, min(air*cap, orig if orig else 1e9, .55*B.dt.max())); B.air = .75*B.need; return B

def turn(B):
    """Бабл для письма столбцами: строка раскладки - это столбец, первый столбец справа."""
    W = B.mask.shape[1]; f = lambda m: m[:, ::-1].T.copy(); V = Bubble(**B.__dict__); V.mask, V.wall, V.full, V.ink = (f(q) for q in (B.mask, B.wall, B.full, B.ink)); V.center = (B.center[1], W-1-B.center[0]); V.src = B
    if getattr(B, 'oval', None) is not None: o = B.oval; V.oval = np.array([o[1], W-1-o[0], o[3], o[2], o[4]])
    return V

def fit_page(items, cap, lead, floor=.86, low=.74):
    """items: [(текст, Bubble, Font, k)]; k - во сколько раз реплика в оригинале крупнее общего размера. Один размер на страницу: самый крупный, при котором
    просторно почти всем; единичный тесный бабл уменьшается сам и не тянет за собой страницу."""
    T_ = [parse(t) for t, *_ in items]; memo = {}
    def one(i, k):
        if (i, k) not in memo: t, B, F, z = items[i]; memo[i, k] = fit(T_[i], B, F, cap*k*z, (F.step or (lead if z < 1.3*F.k else min(lead, 1.35)))*cap*k*z)
        return memo[i, k]
    S = [round(s, 2) for s in np.arange(1, floor-.001, -.03)]; k = S[-1]
    V = [i for i, q in enumerate(items) if q[3] < 1.3*q[2].k] or range(len(items))      # крик крупнее остальных страницу не уменьшает
    for s in S:
        if sum(one(i, s)['ok'] for i in V) >= len(V)-max(1, .15*len(V)): k = s; break
    out = []
    for i in range(len(items)):
        r = one(i, k); s = k; end = low if i in V else .5                            # крик крупнее соседей: ему есть куда уменьшаться
        for z in (s-.03, s-.06, s-.09):                                         # чуть мельче, если разбивка от этого заметно лучше
            if z >= low and r['q'] > .3 and one(i, round(z, 2))['ok'] and one(i, round(z, 2))['q']+3*(s-z) < r['q']-.12: r = one(i, round(z, 2)); break
        while not r['ok'] and s-.03 >= end: s = round(s-.03, 2); n = one(i, s); n = n if i in V else {**n, 'ok': n['gap'] >= .4*items[i][1].need*s}; r = n if n['ok'] or n['gap'] > r['gap']+.4 else r
        out.append(r)
    return out, k

def draw(im, r, F, color=(12, 12, 12), outline=(), ss=8):
    """Вклеить уложенную реплику. outline - кольца [(цвет, ширина)] от внешнего к внутреннему."""
    cap, lead, L = r['cap'], r['lead'], r['lines']
    if F.vert: return _draw_columns(im, r, F, color, outline, 4)
    W = int(max(F.width(line(w)) for w in L)*cap)+60; H = int(lead*len(L)+cap*(1 if F.k == 1. else 2))+30; ix, iy = int(np.floor(r['x']-W/2)), int(np.floor(r['y']-H/2)); A = np.zeros((H*ss, W*ss), np.uint8); sz = F.size(cap, ss)
    for i, ws in enumerate(L):
        rs = line(ws); x = r['x']-ix-F.width(rs)*cap/2+_hang(plain(ws), F, cap); base = r['y']-iy+(i-(len(L)-1)/2)*lead+cap/2-F.low/F.em*cap
        for t, b, it in rs[::-1] if F.rtl else rs:
            w = F.width([(t, b, it)])*cap; pad = 14; a = Image.new('L', (int((w/F.wide+2*pad)*ss), int((3 if F.k == 1. else 4)*cap*ss))); d = ImageDraw.Draw(a); u = pad*ss; fs = F.get(b, sz)
            for f, g, q in fs.runs(t, F.rtl): d.text((u, 2*cap*ss), g, font=f, fill=255, anchor='ls', direction=q); u += f.getlength(g, direction=q)
            sl = F.tilt(b, it); M = np.float32([[F.wide, -sl, (x-pad*F.wide)*ss+sl*(2*cap-cap/2)*ss], [0, 1, (base-2*cap)*ss]]); A = np.maximum(A, cv2.warpAffine(np.array(a), M, (W*ss, H*ss), flags=cv2.INTER_LINEAR)); x += w
    dn = lambda z: cv2.resize(z, (W, H), interpolation=cv2.INTER_AREA)/255.
    for c, w in outline: T._blend(im, dn(cv2.dilate(A, EL(max(1, round(w*ss))))), ix, iy, c)
    T._blend(im, dn(A), ix, iy, color); return im

def _draw_columns(im, r, F, color, outline, ss):
    """Столбцы справа налево. Место посчитано в повёрнутом бабле: x там - высота, y - расстояние от правого края."""
    cap, lead, L = r['cap'], r['lead'], r['lines']; m = len(L); cx, cy = im.shape[1]-1-r['y'], r['x']; H = int(max(F.width(line(w)) for w in L)*cap)+60; W = int(lead*m+2*cap)+40; ix, iy = int(np.floor(cx-W/2)), int(np.floor(cy-H/2)); a = Image.new('L', (W*ss, H*ss)); sz = F.size(cap, ss)
    top = min(cy-F.width(line(w))*cap/2 for w in L) if m > 1 else None            # столбцы начинаются на одной высоте
    for i, ws in enumerate(L):
        rs = line(ws); y = cy-F.width(rs)*cap/2 if top is None else top
        for t, b, _ in rs: column(a, (cx-ix-(i-(m-1)/2)*lead)*ss, (y-iy)*ss, t, F.get(b, sz), sz); y += F.width([(t, b, False)])*cap
    A = np.array(a); dn = lambda z: cv2.resize(z, (W, H), interpolation=cv2.INTER_AREA)/255.
    for c, w in outline: T._blend(im, dn(cv2.dilate(A, EL(max(1, round(w*ss))))), ix, iy, c)
    T._blend(im, dn(A), ix, iy, color); return im

# ---------- звук ровными рисованными буквами ----------
def _nz(rng, sh, s): return cv2.resize(rng.normal(size=(max(2, int(sh[0]/s[1])+2), max(2, int(sh[1]/s[0])+2))).astype(np.float32), (sh[1], sh[0]), interpolation=cv2.INTER_CUBIC)

def _signs(text, up):
    """Знаки, которые можно двигать по одному. Слитное письмо (арабское, хинди) - слово целиком, тайские гласные - вместе с согласной."""
    if any(L_.script(c) in L_.JOINED for c in text): m = re.match(r'(.*?)([!?\u061f\u2026.]*)$', text); return [x for x in (m[1], *m[2]) if x][::-1 if L_.rtl(T.LANG) else 1]
    o = []
    for c in text:
        if o and T.ud.category(c)[0] == 'M': o[-1] += c
        else: o.append(c)
    return o[::-1] if L_.rtl(T.LANG) and not up else o

def sound(im, text, C, M, color, dry=.35, seed=1, weight=None, slant=None, jitter=2.5, outline=(), face=None, size=1.):
    """Буквы встроенного шрифта с щелями сухой кисти. Линия, рост букв и ширина слова - от букв оригинала (C: [(маска, бокс)]).
    dry - сухость кисти: -1 гладко, .35 как маркер, .7 рваная кисть."""
    B = np.array([c[1] for c in C], float); big = B[(B[:, 3]-B[:, 1]) > .5*np.median(B[:, 3]-B[:, 1])]; cx, cy, h = (big[:, 0]+big[:, 2])/2, (big[:, 1]+big[:, 3])/2, big[:, 3]-big[:, 1]; x0, x1 = B[:, 0].min(), B[:, 2].max(); y0, y1 = B[:, 1].min(), B[:, 3].max()
    up = (y1-y0) > 1.8*(x1-x0); text = _signs(text, up); gap = []
    for c in text:                                                                # пробел - просвет после буквы
        if c != ' ': gap.append(0.)
        elif gap: gap[-1] = .36
    text = [c for c in text if c != ' ']; gap = np.array(gap); n = len(text)                                    # слово идёт сверху вниз
    Y_, X_ = np.where(np.any([c[0] for c in C], 0))
    if up: k, b = np.polyfit(Y_, X_, 1); H = lambda u: (y1-y0)/n/1.02
    elif len(big) > 1:
        k, b = np.polyfit(cx, cy, 1); th = min(abs(math.atan(k)), .6); wd = big[:, 2]-big[:, 0]; h = np.maximum((h*math.cos(th)-wd*math.sin(th))/math.cos(2*th), .55*h) if th > .2 else h      # у повёрнутой буквы бокс выше самой буквы
        kh, bh = np.polyfit(cx, h, 1) if len(big) > 2 else (0, h.mean()); H = lambda u: float(np.clip(kh*u+bh, h.min(), h.max()))
    else: k, b, H = 0, cy[0], lambda u: float(h[0])
    cs = 1. if up else math.cos(math.atan(k))
    w0 = weight or float(np.clip(300+2600*M['stroke']/max(M['cap'], 1), 380, 800)); cjk = any(L_.script(c[0]) in ('hani', 'kana', 'hang') for c in text); f = T._font(face or L_.font(T.LANG, w0*(1 if L_.font(T.LANG, w0)[:4] == 'hand' else .75)), 300); sl = float(np.clip(M['tilt'], -.1, .4)) if slant is None else slant; rng = np.random.default_rng(seed+7); G = []
    rf = L_.ref(T.LANG)[0]; rf = rf if any(L_.script(c[0]) == L_.script(rf) for c in text) else 'Н'; q = f.pick(rf).getbbox(rf, anchor='ls'); cap = -q[1] if rf in 'НH' else q[3]-q[1]; low = 0 if rf in 'НH' else q[3]
    for ch in text:
        ch = ch.replace('\u2026', '...'); rt = L_.script(ch[0]) in ('arab', 'hebr'); z = f.runs(ch, rt); a = Image.new('L', (int(f.getlength(ch, rt))+600, 900)); d = ImageDraw.Draw(a); x = 300
        if up and len(ch) == 1 and ch in '\u30fc\u301c\uff5e~-\u2014': b = Image.new('L', (900, 900)); ImageDraw.Draw(b).text((450, 600-cap/2), ch, font=z[0][0], fill=255, anchor='mm'); a = b.rotate(-90, center=(450, 600-cap/2)); a = Image.fromarray(np.array(a)[:, ::-1]) if ch in '\u30fc' else a
        else:
            for g, t, q in z: d.text((x, 600-low), t, font=g, fill=255, anchor='ls', direction=q); x += g.getlength(t, direction=q)
        a = np.array(a); x = np.where(a.max(0) > 128)[0]; G.append(a[:, x[0]:x[-1]+1].astype(np.float32)/255)
    S = 4; HH, WW = im.shape[:2]; A = np.zeros((HH, WW), np.float32); lo, hi = (y0, y1) if up else (x0, x1); m = (np.arange(n)+.5)/n
    hs = np.array([H(lo+(hi-lo)*q) for q in m]); ws = np.array([g.shape[1]/cap for g in G])*hs; gp = (.13+gap)*hs
    if cjk and not up: q = float(np.clip(.85*(hi-lo)/max(1, ws.sum()*cs), 1, 1.4)); hs = hs*q; ws = ws*q; gp = gp*q      # иероглифов меньше, чем было букв: они крупнее
    tot = (hs*1.02).sum()+(gap[:-1]*hs[:-1]).sum() if up else (ws.sum()+gp[:-1].sum())*cs; sq = float(np.clip((hi-lo-(0 if up else abs(math.sin(math.atan(k)))*hs.mean()))/tot, .62, 1.4)); u = (lo+hi)/2-tot*(1 if up else sq)/2
    pad = 60+int(max(0, tot*(1 if up else sq)-(hi-lo))); px0, py0, px1, py1 = max(0, int(x0-pad)), max(0, int(y0-pad)), min(WW, int(x1+pad)), min(HH, int(y1+pad)); Q = np.zeros(((py1-py0)*S, (px1-px0)*S), np.float32)
    for g, hh, w, q, e_ in zip(G, hs, ws, gp, gap):
        st = hh*1.02 if up else w*sq*cs; c = u+st/2; X, Y = (k*c+b, c) if up else (c, k*c+b); Y += rng.normal()*hh*.03; th = (0 if up else math.atan(k))+math.radians(rng.normal()*jitter); sh = g.shape; r = np.clip((np.arange(sh[0])-(600-cap))/cap, 0, 1)[:, None]
        z = _nz(rng, sh, (4, 260)); e = np.clip((r-.55)/.45, 0, 1)+.6*np.clip((.2-r)/.2, 0, 1); g = g*np.clip(1-np.clip((z*.9+e*1.3-2.25+dry)*3, 0, 1), 0, 1); yy, xx = np.mgrid[:sh[0], :sh[1]].astype(np.float32); g = cv2.remap(g, (xx+_nz(rng, sh, (18, 18))*cap*.01).astype(np.float32), (yy+_nz(rng, sh, (26, 40))*cap*.01).astype(np.float32), cv2.INTER_LINEAR)
        s_ = hh/cap; mm = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])@np.array([[s_*(min(1., .8*st/w) if up else sq), -s_*sl], [0, s_*(.86 if up else 1)]])*S; o = np.array([(X-px0)*S, (Y-py0)*S])-mm@np.array([sh[1]/2, 600-cap/2]); g = cv2.GaussianBlur(g, (0, 0), max(.1, .45/(s_*S))); Q = np.maximum(Q, cv2.warpAffine(g, np.hstack([mm, o[:, None]]).astype(np.float32), Q.shape[::-1], flags=cv2.INTER_LINEAR)); u += st+(e_*hh if up else q*sq*cs)
    yy, xx = np.where(Q > .4)                                                     # слово стоит в габаритах оригинала
    if len(yy):
        a0, a1, b0, b1 = xx.min()/S+px0, xx.max()/S+px0, yy.min()/S+py0, yy.max()/S+py0; z = min(1., 1.06*(x1-x0)/(a1-a0), 1.12*(y1-y0)/(b1-b0)); z = max(z, .7)*size; o = np.array([((x0+x1)/2-px0)*S, ((y0+y1)/2-py0)*S])-z*np.array([((a0+a1)/2-px0)*S, ((b0+b1)/2-py0)*S]); Q = cv2.warpAffine(Q, np.float32([[z, 0, o[0]], [0, z, o[1]]]), Q.shape[::-1], flags=cv2.INTER_AREA)
    xx = np.where(Q.max(1 if up else 0) > .4)[0]; sound.wide = np.ptp(xx)/S/max(1., hi-lo) if len(xx) else 1.
    dn = lambda a: cv2.resize(a, (px1-px0, py1-py0), interpolation=cv2.INTER_AREA)
    for c, w in outline: T._blend(im, dn(cv2.dilate(Q, EL(max(1, round(w*S))))), px0, py0, c)
    T._blend(im, dn(Q), px0, py0, color); return im

def sign(im, text, ink, alpha, color, font=None, weight=None, caps=None, rot=None, size=1., outline=(), slant=None):
    """Надпись на предмете (бирка, вывеска, лента, записка): одна строка или несколько через '/'. Наклон, место, размер и толщина каждой строки - с оригинала.
    ink - буквы оригинала, alpha - они же в градациях; rot - наклон в градусах, если он найден неверно (плюс - правый край ниже, как у звуков); outline - кольца [(цвет, ширина)] от внешнего к внутреннему; slant - курсив: .2 - верх букв вправо на пятую часть высоты."""
    import page as P
    L = [' '.join(t.split()) for t in text.split('/')]; n = len(L); Y, X = np.where(ink); c0 = np.array([X.mean(), Y.mean()]); p = np.c_[X, Y]-c0; r0 = float(np.hypot(*p.T).max())
    def prof(a): v = p[:, 1]*math.cos(a)+p[:, 0]*math.sin(a); h = np.histogram(v, np.arange(-r0-1, r0+2, 1.))[0].astype(float); return float((h*h).sum())
    A = np.radians(np.arange(-45, 45.1, .5) if n > 1 else np.arange(-89, 90, .5)); a = -math.radians(rot) if rot is not None else float(A[np.argmax([prof(q) for q in A])])      # строки видны полосами под верным углом
    K = 4; R = int(1.7*r0)+6; M = np.float32([[math.cos(a)/K, math.sin(a)/K, c0[0]-(R*math.cos(a)+R*math.sin(a))], [-math.sin(a)/K, math.cos(a)/K, c0[1]-(-R*math.sin(a)+R*math.cos(a))]])
    soft = cv2.warpAffine(alpha.astype(np.float32), M, (2*R*K, 2*R*K), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP); flat = soft > .5; _, l, s, _ = cv2.connectedComponentsWithStats(flat.astype(np.uint8), connectivity=8); I = [i for i in range(1, len(s)) if s[i, 4] > 2*K*K]
    if not I: return f'надпись «{text}»: буквы оригинала не найдены - проверь area/color'
    mid = {i: s[i, 1]+s[i, 3]/2 for i in I}; big = sorted([i for i in I if s[i, 3] > .5*np.median([s[i, 3] for i in I])], key=mid.get); v = np.array([mid[i] for i in big]); n0 = min(n, len(big)); cut = np.sort(np.argsort(-np.diff(v))[:n0-1]) if n0 > 1 else []
    rows = [list(g) for g in np.split(np.array(big), np.array(cut, int)+1)]
    for i in I:
        if i not in big: min(rows, key=lambda g: abs(np.median([mid[j] for j in g])-mid[i])).append(i)
    N = len(rows); T_ = []; D = []
    for g in rows:
        hs = np.array([s[i, 3] for i in g if i in big], float); T_.append(hs/np.median(hs)); m = P.metrics(np.isin(l, g)); D.append(m)
    h = np.concatenate(T_); typed = text != L_.upper(text, T.LANG); caps = not typed if caps is None else caps; low = typed and not (len(h) > 7 and h.std() < .09)      # регистр - как написан перевод; ровные высоты - оригинал заглавными
    out = []; note = []
    if N < n: note.append(f'строк в оригинале {N}, в переводе {n}: лишние под последней')
    lead = float(np.median(np.diff([np.median([mid[i] for i in g]) for g in rows]))) if N > 1 else None; wmax = max((s[g, 0]+s[g, 2]).max()-s[g, 0].min() for g in map(np.array, rows))
    for k, t in enumerate(L):
        g = np.array(rows[min(k, N-1)]); q = np.array([i for i in g if i in big]); hs = s[q, 3].astype(float); m = np.median(hs); joint = low and np.median(s[q, 2]/hs) > 1.25;      # связный почерк: кусок - целое слово, его рост уже с высокими буквами
        top = hs[(hs > 1.25*m) & (hs < 1.75*m)]; fst = float(hs[np.argmin(s[q, 0])]); cap = float(min(np.median(top), fst if t[:1].isupper() and fst > 1.2*m else 1e9)) if low and len(top) and not joint else float(m) if joint else m*1.42 if low else float(np.percentile(hs, 60))
        foot = s[q, 1]+s[q, 3]; body = foot[np.abs(hs-m) < .15*m] if low else foot; base = float(np.median(body if len(body) else foot)); base += max(0, k-N+1)*(lead or 1.6*cap); st = D[min(k, N-1)]['stroke'] if D[min(k, N-1)] else .13*cap
        w = weight or float(np.clip(np.interp(st/cap, *_hand_scale()), 320, 800)); nm = font or L_.font(T.LANG, w); rf = L_.ref(T.LANG); F0 = T._font(nm, 100); b = F0.pick(rf[0]).getbbox(rf[0], anchor='ls'); unit = -b[1] if rf[0] in 'НH' else (b[3]-b[1])/rf[1]; t = L_.upper(t, T.LANG) if caps else t; rt = L_.rtl(T.LANG)
        F = T._font(nm, 100*cap/unit); W = F.getlength(t, rt); own = (s[g, 0]+s[g, 2]).max()-s[g, 0].min(); room = max(1.12*own, .6*wmax); z = min(1., room/W); z = max(z, .6)*size
        if z < 1: F = T._font(nm, 100*cap*z/unit); W = F.getlength(t, rt)
        if z <= .6*size: note.append(f'ТЕСНО: «{t}», слово короче')
        out.append((t, F, W, (s[g, 0].min()+(s[g, 0]+s[g, 2]).max())/2, base-(1-z)*cap/2, rt, cap*z/K))
    a_ = np.zeros((2*R*K, 2*R*K), np.uint8); tl = P._tilt(P._tilt_curve(soft))
    if slant is None and font is None and tl > .12: note.append(f'буквы оригинала с наклоном {tl:.2f}: добавь slant={tl:.2f}')
    for t, F, W, cx, y, rt, h_ in out:
        x = cx-W/2; b_ = Image.new('L', a_.shape[::-1]); d = ImageDraw.Draw(b_)
        for f, u, dr in F.runs(t, rt): d.text((x, y), u, font=f, fill=255, anchor='ls', direction=dr); x += f.getlength(u, direction=dr)
        a_ = np.maximum(a_, cv2.warpAffine(np.array(b_), np.float32([[1, -slant, slant*(y-h_*K/2)], [0, 1, 0]]), a_.shape[::-1], flags=cv2.INTER_LINEAR) if slant else np.array(b_))
    H_, W_ = im.shape[:2]; x0, y0, x1, y1 = max(0, int(c0[0]-1.5*R)), max(0, int(c0[1]-1.5*R)), min(W_, int(c0[0]+1.5*R)+1), min(H_, int(c0[1]+1.5*R)+1); Z = 4; q = np.linalg.inv(np.vstack([M, [0, 0, 1]])); S_ = np.array([[1/Z, 0, x0], [0, 1/Z, y0], [0, 0, 1]])
    al = cv2.warpAffine(np.array(a_).astype(np.float32)/255, (q@S_)[:2].astype(np.float32), ((x1-x0)*Z, (y1-y0)*Z), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    for c, w in [*outline, (color, 0)]: T._blend(im, cv2.resize(cv2.dilate(al, EL(max(1, round(w*Z)))) if w else al, (x1-x0, y1-y0), interpolation=cv2.INTER_AREA), x0, y0, c)
    return f"надпись «{' / '.join(o[0] for o in out)}»: наклон {-math.degrees(a):.0f}°, буквы "+', '.join(f'{o[6]:.0f}' for o in out)+' px'+(', заглавные' if caps else '')+''.join('. '+x for x in note)

def _hand_scale():
    """Толщина линии к высоте заглавной у встроенного шрифта -> вес."""
    import page as P
    P.match_hand(dict(stroke=1., cap=8., wide=.7, tilt=0.)); w = sorted(k for k in P._cal if isinstance(k, int)); return [P._cal[k][0] for k in w], w
