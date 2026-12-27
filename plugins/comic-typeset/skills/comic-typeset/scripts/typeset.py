"""Инструменты для клина и тайпсета страниц комикса. Подключение:
    import sys; sys.path.insert(0, '<папка скилла>/scripts'); import typeset as T
Картинка везде - numpy RGB uint8, координаты - пиксели страницы (x0, y0, x1, y1)."""
import os, re, sys, tempfile, itertools, unicodedata as ud
import numpy as np, cv2
from scipy.spatial import cKDTree
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import splprep, splev
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lang as G_

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'assets')
SS = 8                                            # сглаживание

# ---------- файл ----------
def load(path):
    s = Image.open(path)
    from PIL import ImageOps
    meta = {k: s.info[k] for k in ('icc_profile', 'dpi') if s.info.get(k)}
    return np.array(ImageOps.exif_transpose(s).convert('RGB')), meta

def save(im, path, meta=None):
    Image.fromarray(im).save(path, **(meta or {}))

def zoom(im, box, k, path, grid=0):
    """Крупный план; grid=10 подпишет координаты страницы."""
    x0, y0, x1, y1 = box
    a = cv2.resize(im[y0:y1, x0:x1], None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    if grid:
        for x in range(-(-x0 // grid) * grid, x1, grid):
            cv2.line(a, ((x-x0)*k, 0), ((x-x0)*k, a.shape[0]), (0, 120, 255), 1)
            cv2.putText(a, str(x), ((x-x0)*k+2, 12), 0, .42, (255, 0, 200), 1)
        for y in range(-(-y0 // grid) * grid, y1, grid):
            cv2.line(a, (0, (y-y0)*k), (a.shape[1], (y-y0)*k), (0, 120, 255), 1)
            cv2.putText(a, str(y), (2, (y-y0)*k+12), 0, .42, (255, 0, 200), 1)
    Image.fromarray(a).save(path)

# ---------- клин ----------
def pieces(im, box, dark=True, thr=60):
    """Куски надписи внутри box: список (id, (x0,y0,x1,y1), площадь) слева направо.
    Всё, что касается края box (контур бабла), пропускается."""
    x0, y0, x1, y1 = box
    r = im[y0:y1, x0:x1].astype(int)
    bg = np.median(r.reshape(-1, 3), 0)
    d = (np.abs(r - bg).max(2) > thr)
    n, l, s, _ = cv2.connectedComponentsWithStats(d.astype(np.uint8), connectivity=8)
    H, W = d.shape
    out = [(i, (s[i,0]+x0, s[i,1]+y0, s[i,0]+s[i,2]+x0, s[i,1]+s[i,3]+y0), int(s[i,4]))
           for i in range(1, n) if s[i,0] > 0 and s[i,1] > 0 and s[i,0]+s[i,2] < W and s[i,1]+s[i,3] < H]
    return sorted(out, key=lambda t: t[1][0]), l

def erase_flat(im, box, keep=(), thr=60, grow=2):
    """Стереть надпись на ровной заливке. keep - id из pieces(), которые остаются на месте."""
    ps, l = pieces(im, box, thr=thr)
    x0, y0, x1, y1 = box; r = im[y0:y1, x0:x1]
    bg = np.array([np.bincount(r[..., k].ravel()).argmax() for k in range(3)], np.uint8)
    k = np.ones((2*grow+1,)*2, np.uint8)
    kill = cv2.dilate(np.isin(l, [p[0] for p in ps if p[0] not in keep]).astype(np.uint8), k) > 0
    if len(keep): kill &= ~(cv2.dilate(np.isin(l, list(keep)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    r[kill] = bg
    return bg

def letter_mask(im, poly, test, grow=2):
    """Маска букв поверх рисунка. poly - многоугольник вокруг надписи,
    test(r,g,b) -> bool-массив: какие пиксели считать буквами."""
    H, W = im.shape[:2]; b = np.zeros((H, W), np.uint8)
    cv2.fillPoly(b, [np.array(poly, np.int32)], 1)
    a = im.astype(int); m = (test(a[..., 0], a[..., 1], a[..., 2]) & (b > 0)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*grow+1,)*2)) > 0

def fill_along(im, mask, slope=0., axis='h', unknown=None):
    """Восстановить рисунок под буквами вдоль линий рисунка (решётка, край стола, доски).
    slope - наклон линий: dy/dx для axis='h', dx/dy для axis='v'; число или f(x, y)."""
    H, W = mask.shape; un = mask if unknown is None else unknown; ys, xs = np.where(mask)
    if not len(ys): return
    sl = np.array([slope(x, y) for y, x in zip(ys, xs)]) if callable(slope) else np.full(len(ys), float(slope)); src = im.astype(np.float32); num = np.zeros((len(ys), 3)); den = np.zeros(len(ys))
    for sg in (-1, 1):
        live = np.arange(len(ys))
        for k in range(1, 400):
            if not len(live): break
            a = ys[live]+(sg*k*sl[live] if axis == 'h' else sg*k); b = xs[live]+(sg*k if axis == 'h' else sg*k*sl[live]); a, b = np.round(a).astype(int), np.round(b).astype(int)
            ok = (a >= 0) & (a < H) & (b >= 0) & (b < W); live, a, b = live[ok], a[ok], b[ok]; hit = ~un[a, b]
            num[live[hit]] += src[a[hit], b[hit]]/k; den[live[hit]] += 1/k; live = live[~hit]
    g = den > 0; im[ys[g], xs[g]] = (num[g]/den[g][:, None]+.5).astype(np.uint8)

def fill_smooth(im, mask, unknown=None):
    """Гладкое заполнение: небо, градиент, стена."""
    un = mask if unknown is None else unknown; ys, xs = np.where(mask); p = 12; H, W = mask.shape
    y0, y1, x0, x1 = max(0, ys.min()-p), min(H, ys.max()+p+1), max(0, xs.min()-p), min(W, xs.max()+p+1); c = im[y0:y1, x0:x1]; u = un[y0:y1, x0:x1]; m = mask[y0:y1, x0:x1]
    w = (~u).astype(np.float32); f = c.astype(np.float32)*w[..., None]; out = np.zeros_like(f); todo = np.ones(u.shape, bool)
    for s in (2, 4, 7, 12, 20, 40):
        a = cv2.GaussianBlur(f, (0, 0), s); b = cv2.GaussianBlur(w, (0, 0), s); g = todo & (b > .12); out[g] = a[g]/b[g][:, None]; todo &= ~g
    out = np.where(u[..., None], out, c); q = cv2.GaussianBlur(out.astype(np.float32), (0, 0), 1.5); c[m] = np.clip(q[m]+.5, 0, 255).astype(np.uint8)

def fill_texture(im, mask, unknown=None, R=60, hints=None):
    """Заполнить копией соседнего участка: растр манги, кирпич, трава, ткань. Сдвиг подбирается сам."""
    un = mask if unknown is None else unknown; H, W = mask.shape; ys, xs = np.where(mask); ring = (cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & ~un; ry, rx = np.where(ring)
    if not len(ry): return None
    i = np.random.default_rng(0).permutation(len(ry))[:300]; ry, rx = ry[i], rx[i]; ref = im[ry, rx].astype(int); j = np.random.default_rng(1).permutation(len(ys))[:200]; Y, X = ys[j], xs[j]
    def cost(dy, dx):
        a, b = Y+dy, X+dx
        if a.min() < 0 or b.min() < 0 or a.max() >= H or b.max() >= W or un[a, b].any(): return 1e9
        a, b = ry+dy, rx+dx; g = (a >= 0) & (b >= 0) & (a < H) & (b < W); g[g] = ~un[a[g], b[g]]
        return 1e9 if g.mean() < .6 else np.abs(im[a[g], b[g]].astype(int)-ref[g]).mean()+.004*np.hypot(dx, dy)
    best = min(((cost(*h), h) for h in (hints or [])), key=lambda q: q[0], default=(1e9, None))
    if best[0] > 4: best = min([best]+[(cost(dy, dx), (dy, dx)) for dy in range(-R, R+1) for dx in range(-R, R+1) if abs(dy)+abs(dx) > 4], key=lambda q: q[0])
    if best[0] >= 1e9: return None
    if hints is not None and best[1] not in hints: hints.insert(0, best[1])
    a, b = ys+best[1][0], xs+best[1][1]; g = (a >= 0) & (b >= 0) & (a < H) & (b < W); g[g] = ~un[a[g], b[g]]; im[ys[g], xs[g]] = im[a[g], b[g]]
    return best[0]

def fill_auto(im, mask, tile=26, avoid=None):
    """Восстановить фон под надписью. Маска режется на участки, способ для каждого выбирается проверкой
    на известной полоске рядом. avoid - линии рисунка цвета букв, которых касается надпись: их цвет в заливку не брать. -> (средняя ошибка, {способ: сколько раз})"""
    BAD = (255, 0, 255); src = im.copy(); un = mask.copy() if avoid is None else mask | avoid; src[un] = BAD; used, errs, hints = {}, [], []; ways = {'smooth': fill_smooth}; K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    for ax in 'hv':
        for s in (-.6, -.4, -.25, -.12, -.05, 0, .05, .12, .25, .4, .6): ways[f'{ax}{s:+}'] = lambda i, m, u, a=ax, q=s: fill_along(i, m, q, a, u)
    def local(m):
        Y, X = np.where(m); p = 85; return np.s_[max(0, Y.min()-p):Y.max()+p, max(0, X.min()-p):X.max()+p]
    def test(m):
        S = local(m); ms, us, base = m[S], un[S], src[S]; ring = (cv2.dilate(ms.astype(np.uint8), K) > 0) & ~us
        if ring.sum() < 25: return None
        u = us | ring; b0 = base.copy(); b0[u] = BAD; r = {}; ref = base[ring].astype(int)
        for nm, fn in ways.items(): t = b0.copy(); fn(t, ms | ring, u); r[nm] = np.abs(t[ring].astype(int)-ref).mean() + (0 if nm == 'smooth' else .4)
        return r
    def put(m, nm):
        S = local(m); ms, us = m[S], un[S]; t = src[S].copy()
        if nm == 'texture': fill_texture(t, ms, us, hints=hints)
        else: ways[nm](t, ms, us)
        left = ms & (t == BAD).all(2)
        if left.any(): fill_smooth(t, left, us & ~(ms & ~left))
        src[S][ms] = t[ms]; un[S][ms] = False; used[nm] = used.get(nm, 0)+1
    n, l = cv2.connectedComponents(cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)))
    for k in range(1, n):
        c = (l == k) & mask; cy, cx = np.where(c); gy = np.linspace(cy.min(), cy.max()+1, max(1, round(np.ptp(cy)/tile))+1).astype(int); gx = np.linspace(cx.min(), cx.max()+1, max(1, round(np.ptp(cx)/tile))+1).astype(int); parts = []
        for y0, y1 in zip(gy, gy[1:]):
            for x0, x1 in zip(gx, gx[1:]):
                m = np.zeros_like(mask); m[y0:y1, x0:x1] = c[y0:y1, x0:x1]
                if m.any(): parts.append((m, test(m)))
        sc = [r for _, r in parts if r]; G_ = min(ways, key=lambda w: sum(min(r[w], 40) for r in sc)) if sc else 'smooth'
        parts.sort(key=lambda q: -(q[1] is not None))
        for m, r in parts:                                                  # один способ на букву, другой - только если он заметно лучше
            r = r or test(m) or {G_: 0}; nm = min(r, key=r.get); nm = nm if r[nm] < .6*r.get(G_, 1e9) or G_ not in r else G_; e = r[nm]
            if e > 7:                                                       # линии и градиент не подошли - вероятно, фактура
                S = local(m); ring = (cv2.dilate(m[S].astype(np.uint8), K) > 0) & ~un[S]; t = src[S].copy(); q = fill_texture(t, m[S], un[S], hints=hints)
                if q is not None and q < .55*e: nm, e = 'texture', q
            errs.append(e*m.sum()); put(m, nm)
    im[mask] = src[mask]; return float(sum(errs)/max(1, mask.sum())), used

def fill_regions(im, mask, inks=(), edges=(), pad=14, S=4, dark=85):
    """Восстановить рисунок по участкам. inks: [(цвет, толщина, [(x,y),...])] - контуры, дорисовать
    через маску; edges: [[(x,y),...]] - границы цветов без контура (тень/свет).
    dark: пиксели темнее считаются линиями и не служат источником цвета; если сам рисунок тёмный - dark=0."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import spsolve
    from scipy.ndimage import distance_transform_edt as edt
    ys, xs = np.where(mask); y0, y1 = max(0, ys.min()-pad), ys.max()+pad; x0, x1 = max(0, xs.min()-pad), xs.max()+pad
    c = im[y0:y1, x0:x1].copy(); m = mask[y0:y1, x0:x1]; h, w = m.shape
    up = lambda a: np.repeat(np.repeat(a, S, 0), S, 1)
    def line(a, p, val, wd):
        q = np.round(((_curve(p) - [x0, y0]) * S - .5) * 16).astype(np.int32)[:, None]
        cv2.polylines(a, [q], False, val, max(1, int(round(wd*S))), cv2.LINE_AA, 4)
    C = up(c).astype(float); M = up(m); H, W = M.shape
    dk = cv2.dilate((c.max(2) < dark).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    bar = np.zeros((H, W), np.uint8)
    for _, wd, p in inks: line(bar, p, 255, wd*.6)
    for p in edges: line(bar, p, 255, .5)
    bad = up(dk & ~m) | (bar > 60); unk = M & ~bad; ok = ~M & ~bad
    ix = -np.ones((H, W), int); N = int(unk.sum()); ix[unk] = np.arange(N); Y, X = np.where(unk)
    near = edt(~ok, return_distances=False, return_indices=True)
    b = 1e-9*C[near[0], near[1]][Y, X]; deg = np.full(N, 1e-9); R, K, V = [], [], []; i = np.arange(N)
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        a, e = np.clip(Y+dy, 0, H-1), np.clip(X+dx, 0, W-1); u, s = unk[a, e], ok[a, e]; deg += u | s
        R.append(i[u]); K.append(ix[a, e][u]); V.append(-np.ones(u.sum())); b[s] += C[a[s], e[s]]
    A = csr_matrix((np.concatenate(V+[deg]), (np.concatenate(R+[i]), np.concatenate(K+[i]))), (N, N)).tocsc()
    C[Y, X] = np.stack([spsolve(A, b[:, k]) for k in range(3)], 1)
    fi = edt(~(unk | ok), return_distances=False, return_indices=True); hole = M & ~unk
    C[hole] = C[fi[0], fi[1]][hole]
    for col, wd, p in inks:
        a = np.zeros((H, W), np.uint8); line(a, p, 255, wd*.75); a = (a/255.)[..., None]; C = C*(1-a) + np.array(col)*a
    D = cv2.resize(np.clip(C, 0, 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_AREA)
    c[m] = D[m]; im[y0:y1, x0:x1] = c

# ---------- реплики ----------
_fc = {}
def _dir(n):
    """Папка шрифта Fontsource; скачивается из npm один раз."""
    d = os.path.join(tempfile.gettempdir(), 'fontsource', n)
    if not os.path.isdir(os.path.join(d, 'package')):
        import subprocess, shutil
        os.makedirs(d, exist_ok=True); q = subprocess.run(['npm', 'pack', f'@fontsource/{n}', '--silent'], cwd=d, capture_output=True)
        q = q if q.returncode else subprocess.run('tar xzf *.tgz && rm -f *.tgz', cwd=d, shell=True, capture_output=True)
        if q.returncode: shutil.rmtree(d, True); raise RuntimeError(f'шрифт {n} не скачался: возьми hand или путь к .ttf')
    return d
def _ttf(src):
    """woff2 -> ttf во временной папке. -> (путь, какие буквы есть)"""
    if src not in _fc:
        from fontTools.ttLib import TTFont
        try: import brotli                                                      # без него шрифты woff2 не открываются
        except ImportError:
            import subprocess, sys, importlib; subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--break-system-packages', 'brotli'], check=True, capture_output=True); importlib.invalidate_caches(); sys.modules.pop('fontTools.ttLib.woff2', None)
        o = src
        if src.endswith('.woff2'):                                                # распаковка иероглифов долгая - храним готовое
            import hashlib; o = os.path.join(tempfile.gettempdir(), 'fontsource', '_ttf', hashlib.md5(f'{src}{os.path.getmtime(src)}'.encode()).hexdigest()+'.ttf')
            if not os.path.exists(o): os.makedirs(os.path.dirname(o), exist_ok=True); t = TTFont(src, recalcBBoxes=False, recalcTimestamp=False); t.flavor = None; q = f'{o}.{os.getpid()}'; t.save(q); os.replace(q, o)
        t = TTFont(o, fontNumber=0, lazy=True); _fc[src] = o, frozenset(t.getBestCmap() or {}); t.close()
    return _fc[src]

LANG = 'ru'; MISSED = {}                                                         # язык перевода; буквы, которых не было в выбранном шрифте
PLAIN = re.compile(r"(?<![A-Za-z\u00c0-\u024f\u1e00-\u1eff\u2019'])I(?=[A-Za-z\u00c0-\u024f\u1e00-\u1eff])|(?<=[A-Za-z\u00c0-\u024f\u1e00-\u1eff])I|[\u00cc-\u00cf\u0128\u012a\u012c\u012e\u0130\u0406\u0407]")      # I с засечками - только местоимение I, в словах - простая палочка
class Faces:
    """Шрифт одного кегля, собранный из файлов по письменностям. Буквы, которой нет, берутся из близкого шрифта."""
    def __init__(self, name, sz):
        n, *o = name.split(':') if not os.path.exists(name) else [name]; self.name, self.n, self.sz, self.o = name, n, sz, [float(x) for x in o]; self.w = self.o[0] if o else 515 if n == 'hand' else 400; self.got, self.of = {}, {}
        if not os.path.exists(name) and n != 'hand': _dir(n)
    def files(self):
        """(письменность, файл) - по одному на письменность, вес ближайший."""
        if os.path.exists(self.name): return [('', self.name)]
        if self.n == 'hand': return [(p, os.path.join(ASSETS, f'hand-{p}.woff2')) for p in ('cyrillic', 'latin', 'latin-ext', 'vietnamese', 'cyrillic-ext', 'plain', 'plain-ext')]
        if not hasattr(self, '_f'):
            b = {}
            for f in sorted(os.listdir(d := f'{_dir(self.n)}/package/files')):
                m = re.fullmatch(re.escape(self.n)+r'-([a-z][a-z-]*?)-(\d+)-normal\.woff2', f)
                if m and (m[1] not in b or abs(int(m[2])-self.w) < abs(b[m[1]][0]-self.w)): b[m[1]] = int(m[2]), f'{d}/{f}'
            self._f = [(k, v[1]) for k, v in b.items()]
        return self._f
    def face(self, src):
        if src not in self.got:
            f = ImageFont.truetype(_ttf(src)[0], self.sz)
            if self.n == 'hand': v = self.o+[515, 60, 6][len(self.o):]; f.set_variation_by_axes([v[0], v[1], v[2], 0])
            self.got[src] = f
        return self.got[src]
    def own(self, ch):
        """Файл этого шрифта с буквой ch | None."""
        w = G_.subsets(G_.script(ch)); fs = sorted(self.files(), key=lambda q: w.index(q[0]) if q[0] in w else 99); return next((p for k, p in fs if ord(ch) in _ttf(p)[1]), None) or self._part(ord(ch))
    def _part(self, u):
        """Иероглифические шрифты разрезаны на части, и в общем файле есть не всё: часть с нужным знаком указана в css."""
        if self.n == 'hand' or os.path.exists(self.name): return None
        if not hasattr(self, '_css'):
            d = f'{_dir(self.n)}/package'; w = min((int(f[:-4]) for f in os.listdir(d) if re.fullmatch(r'\d+\.css', f)), key=lambda x: abs(x-self.w)); self._css = [(f'{d}/{m[1]}', [[int(x, 16) for x in q.strip()[2:].split('-')] for q in m[2].split(',')]) for m in re.finditer(r'url\(\./([^)]*?-normal-\d+\.woff2)\).*?unicode-range: ([^;]*);', open(f'{d}/{w}.css').read(), re.S)]
        return next((p for p, r in self._css if any(q[0] <= u <= q[-1] for q in r) and u in _ttf(p)[1]), None)
    def pick(self, ch):
        """Шрифт для буквы."""
        if ch not in self.of:
            p = self.own(ch)
            if p: self.of[ch] = self.face(p)
            else:
                self.of[ch] = None
                for n in G_.fonts(G_.script(ch), LANG):
                    if n == self.n: continue
                    try: f = _font(f'{n}:{int(self.w)}', self.sz); q = f.own(ch)
                    except RuntimeError: continue
                    if q: self.of[ch] = f.face(q); MISSED.setdefault((self.n, n), set()).add(ch); break
                if self.of[ch] is None: self.of[ch] = self.pick('?') if ch != '?' else self.face(self.files()[0][1]); MISSED.setdefault((self.n, None), set()).add(ch)
        return self.of[ch]
    def __getitem__(self, i): return self.pick('Н' if i == 0 else 'H')
    def runs(self, s, rtl=False):
        """Куски строки слева направо: [(шрифт, текст, направление)]."""
        o = []; f = None; s = PLAIN.sub(lambda m: chr(0xE000+ord(m[0])), s) if self.n == 'hand' else s
        for ch in s:
            g = f if f is not None and (ud.combining(ch) or ch in '\u200c\u200d\ufe0e\ufe0f' or ud.category(ch) in ('Mc', 'Me')) else self.pick(ch)
            if g is f: o[-1][1] += ch
            else: o.append([g, ch]); f = g
        if not rtl: return [(g, t, None) for g, t in o]
        L = []                                                                    # письмо справа налево: латиница и числа внутри строки читаются слева направо
        for g, t in o:
            for q in re.findall(r'[A-Za-z0-9\u00c0-\u052f\ue000-\uf8ff]+(?:[ .,:\'-]+[A-Za-z0-9\u00c0-\u052f\ue000-\uf8ff]+)*|[^A-Za-z0-9\u00c0-\u052f\ue000-\uf8ff]+', t): L.append((g, q, 'ltr' if re.match(r'[A-Za-z0-9\u00c0-\u052f\ue000-\uf8ff]', q) else 'rtl'))
        out = []; i = 0
        while i < len(L):
            j = i+1
            while L[i][2] == 'ltr' and j < len(L) and L[j][2] == 'ltr': j += 1
            out = L[i:j]+out; i = j
        return out
    def getlength(self, s, rtl=False): return sum(f.getlength(t, direction=d) for f, t, d in self.runs(s, rtl))

def _font(name, sz):
    """'hand[:вес[:неровность[:пляска]]]' - встроенный рукописный; '/путь/шрифт.ttf'; 'oswald[:600]' - любой шрифт Fontsource."""
    k = name, sz, LANG
    if k not in _fc: _fc[k] = Faces(name, sz)
    return _fc[k]

def _dt(m):
    return cv2.distanceTransform(np.pad(m, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]

def _blend(im, a, x, y, col):
    H, W = im.shape[:2]; h, w = a.shape; X0, Y0, X1, Y1 = max(0, x), max(0, y), min(W, x+w), min(H, y+h)
    a = a[Y0-y:Y1-y, X0-x:X1-x][..., None]; r = im[Y0:Y1, X0:X1]
    r[:] = np.clip(r*(1-a) + np.array(col, float)*a + .5, 0, 255).astype(np.uint8)

# ---------- рисованные звуки ----------
SQ = 6
def _curve(p, n=160):
    p = np.array(p, float)
    if len(p) == 2: return p[0] + (p[1]-p[0])*np.linspace(0, 1, n)[:, None]
    return np.array(splev(np.linspace(0, 1, n), splprep(p.T, s=0, k=min(3, len(p)-1))[0])).T

def _noise(rg,x,knots,amp):
    k=np.linspace(x.min()-1e-6,x.max()+1e-6,knots); return np.interp(x,k,rg.normal(0,1,knots))*amp
def _stroke(q,w,rg,shape,w0=1.,w1=1.,start='round',end='prong',rough=.05,slits=1.,mid=0.):
    """q - путь в px; w - толщина; w0,w1 - нажим в начале и конце; концы: round|prong|point"""
    H,W=shape; L=np.linalg.norm(np.diff(q,axis=0),axis=1).sum(); e=w*1.6
    a=q[0]-(q[3]-q[0])/ (np.linalg.norm(q[3]-q[0])+1e-9)*np.linspace(e,.01,14)[:,None]; b=q[-1]+(q[-1]-q[-4])/(np.linalg.norm(q[-1]-q[-4])+1e-9)*np.linspace(.01,e,14)[:,None]
    P=np.vstack([a,q,b]); t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]
    n=max(60,int(t[-1]*3)); tt=np.linspace(0,t[-1],n); P=np.stack([np.interp(tt,t,P[:,i]) for i in(0,1)],1); s=tt-e          # s: 0..L вдоль штриха
    m=w*1.3+3; x0,y0=np.maximum(0,np.floor(P.min(0)-m)).astype(int); x1,y1=np.minimum([W,H],np.ceil(P.max(0)+m)).astype(int); out=np.zeros((H,W),np.float32)
    if x1<=x0 or y1<=y0: return out
    X,Y=np.meshgrid((np.arange((x1-x0)*SQ)+.5)/SQ+x0,(np.arange((y1-y0)*SQ)+.5)/SQ+y0); xy=np.stack([X.ravel(),Y.ravel()],1)
    T=np.gradient(P,axis=0); T/=np.linalg.norm(T,axis=1)[:,None]+1e-9
    d,i=cKDTree(P).query(xy,distance_upper_bound=w*1.1+1); ok=np.isfinite(d); i=np.where(ok,i,0); r=xy-P[i]
    v=r[:,0]*-T[i,1]+r[:,1]*T[i,0]; u=s[i]+(r*T[i]).sum(1); U=np.clip(u/max(L,1e-6),0,1)
    hw=w/2*((w0+(w1-w0)*U)+mid*np.sin(np.pi*U)); 
    for kind,far in((start,u),(end,L-u)):
        if kind=='point': hw=hw*np.sqrt(np.clip(far/(w*3.2)+.02,0,1))
    vv=v/np.maximum(hw,.2)
    for sg in(-1,1):                                        # живая кромка
        k=_noise(rg,np.linspace(0,1,64),max(4,int(L/w*2.2)),rough); hw=np.where(np.sign(v)==sg,hw*(1+np.interp(U,np.linspace(0,1,64),k)),hw)
    A=ok&(np.abs(v)<hw)
    def cut(kind,vv):
        if kind=='point': return None
        if kind=='round': return -w*.36*np.sqrt(np.clip(1-vv**2,0,1))+_noise(rg,np.clip(vv,-1,1),5,w*.07)
        g=np.linspace(-1,1,41); m_=int(rg.integers(3,6)); c=np.sort(rg.uniform(-1,1,m_)); z=np.interp(g,np.linspace(-1,1,m_*2+1),np.where(np.arange(m_*2+1)%2,rg.uniform(-.55,-.1,m_*2+1),rg.uniform(0,.5,m_*2+1)))*w
        return np.interp(np.clip(vv,-1,1),g,z)+rg.normal(0,.12*w)*vv
    c=cut(start,vv)
    if c is not None: A&=u>c
    else: A&=(u>-w*.1)
    c=cut(end,vv)
    if c is not None: A&=u<L-c
    else: A&=(u<L+w*.1)
    al=A.astype(np.float32)
    for kind,base,dr in((start,0,1),(end,L,-1)):            # щели от концов внутрь
        if kind!='prong': continue
        for _ in range(rg.poisson(1.05*slits)):
            v0=rg.uniform(-.65,.65); ln=min(rg.uniform(.7,2.4)*w,L*.42); wd=rg.uniform(.10,.2); dist=(u-base)*dr
            al*=~((dist<ln)&(np.abs(vv-v0-.12*np.sin(dist/w*2))<wd*np.clip(1-dist/ln,0,1)))
    for _ in range(rg.poisson(.35*slits)):                  # редкий просвет в середине
        v0=rg.uniform(-.55,.55); c0=rg.uniform(.25,.75)*L; ln=rg.uniform(.6,1.6)*w; z=np.clip(1-np.abs(u-c0)/ln,0,1); al*=1-.75*(np.abs(vv-v0)<.09*np.sqrt(z))
    out[y0:y1,x0:x1]=cv2.resize(al.reshape(X.shape),(int(x1-x0),int(y1-y0)),interpolation=cv2.INTER_AREA); return out

# глиф: ширина, [(роль, точки)]. роли: s стойка, b верхняя перекладина, h нижняя, x короткая поперечина, c дуга, d точка, t хвостик
_O=[('c',[(.56,.0),(.2,.1),(.02,.55),(.2,.98),(.48,1)]),('c',[(.42,.02),(.75,.12),(.84,.5),(.7,.9),(.34,1.0)])]
def _sh(st,dx): return [(r,[(x+dx,y) for x,y in p]) for r,p in st]
_SOFT=[('s',[(.12,0),(.07,.5),(.09,1)]),('c',[(.1,.5),(.45,.44),(.68,.7),(.48,.95),(.07,1)])]
_E=[('s',[(.1,0),(.06,.5),(.1,1)]),('b',[(.05,.04),(.35,0),(.68,-.06)]),('x',[(.1,.5),(.55,.43)]),('h',[(.06,1),(.4,.99),(.72,.92)])]
_I=[('s',[(.08,0),(.05,.5),(.07,1)]),('s',[(.06,.97),(.4,.5),(.74,.02)]),('s',[(.72,-.03),(.7,.5),(.74,1.02)])]
_SHA=[('s',[(.08,.02),(.04,.5),(.07,.96)]),('s',[(.5,.06),(.48,.5),(.5,.96)]),('s',[(.94,-.03),(.92,.5),(.95,1)]),('h',[(.02,.97),(.5,1.),(1.,.93)])]
G={
'А':(.82,[('s',[(.46,-.02),(.3,.45),(-.02,1)]),('s',[(.42,0),(.6,.5),(.82,1.02)]),('x',[(.1,.66),(.72,.58)])]),
'Б':(.74,[('s',[(.12,0),(.07,.5),(.1,1)]),('b',[(.04,.05),(.35,0),(.72,-.03)]),('c',[(.1,.46),(.5,.42),(.72,.68),(.5,.95),(.06,1)])]),
'В':(.74,[('s',[(.1,.02),(.06,.5),(.1,1)]),('c',[(.04,.05),(.45,-.02),(.6,.2),(.42,.42),(.12,.48)]),('c',[(.12,.47),(.6,.5),(.74,.76),(.5,.97),(.06,1)])]),
'Г':(.68,[('s',[(.12,.02),(.08,.5),(.1,1)]),('b',[(.04,.06),(.35,0),(.68,-.02)])]),
'Д':(.96,[('s',[(.46,0),(.36,.45),(.16,.82)]),('s',[(.44,0),(.62,.4),(.76,.82)]),('h',[(0,.84),(.5,.8),(.96,.8)]),('t',[(.04,.84),(.0,1.08)]),('t',[(.92,.8),(.96,1.06)])]),
'Е':(.72,_E),
'Ё':(.72,_E+[('d',[(.2,-.26),(.21,-.2)]),('d',[(.52,-.3),(.53,-.24)])]),
'Ж':(1.14,[('s',[(.56,-.02),(.54,.5),(.57,1.02)]),('s',[(.02,.02),(.3,.4),(.52,.5)]),('s',[(.5,.5),(.25,.65),(-.02,1)]),('s',[(1.1,-.04),(.85,.35),(.58,.5)]),('s',[(.58,.5),(.85,.65),(1.14,1)])]),
'З':(.68,[('c',[(.02,.12),(.35,-.04),(.62,.18),(.42,.42),(.22,.46)]),('c',[(.24,.46),(.66,.52),(.66,.85),(.34,1.02),(-.02,.88)])]),
'И':(.78,_I),'Й':(.78,_I+[('x',[(.2,-.28),(.38,-.17),(.6,-.32)])]),
'К':(.8,[('s',[(.1,-.02),(.06,.5),(.08,1.02)]),('s',[(.78,.12),(.42,.34),(.1,.5)]),('s',[(.2,.44),(.46,.7),(.8,1.)])]),
'Л':(.82,[('s',[(.46,0),(.38,.5),(.2,.88),(-.02,1)]),('s',[(.42,0),(.6,.5),(.82,1.02)])]),
'М':(.96,[('s',[(.14,.05),(.08,.5),(.02,1.02)]),('s',[(.12,.02),(.3,.38),(.48,.66)]),('s',[(.48,.66),(.66,.3),(.86,-.06)]),('s',[(.85,-.04),(.88,.5),(.94,1)])]),
'Н':(.8,[('s',[(.1,0),(.06,.5),(.08,1)]),('s',[(.74,-.03),(.72,.5),(.76,1.02)]),('x',[(.06,.54),(.4,.5),(.74,.46)])]),
'О':(.86,_O),
'П':(.8,[('s',[(.12,.04),(.07,.5),(.09,1)]),('b',[(.02,.07),(.4,0),(.8,-.02)]),('s',[(.74,0),(.72,.5),(.75,1.02)])]),
'Р':(.7,[('s',[(.14,.02),(.09,.5),(.08,1.04)]),('c',[(.02,.1),(.4,-.04),(.7,.16),(.5,.46),(.12,.56)])]),
'С':(.74,[('c',[(.74,.16),(.5,-.02),(.12,.2),(.04,.62),(.3,1.),(.74,.86)])]),
'Т':(.86,[('b',[(-.02,.1),(.4,0),(.86,-.03)]),('s',[(.44,.03),(.42,.5),(.45,1.03)])]),
'У':(.8,[('s',[(.02,0),(.18,.32),(.42,.56)]),('s',[(.8,-.05),(.55,.45),(.3,.85),(.06,1.05)])]),
'Ф':(1.,[('s',[(.5,-.06),(.49,.5),(.5,1.08)]),('c',[(.5,.16),(.1,.2),(.02,.48),(.2,.74),(.5,.72)]),('c',[(.5,.16),(.9,.18),(.98,.46),(.8,.74),(.5,.73)])]),
'Х':(.82,[('s',[(.02,0),(.4,.5),(.82,1.02)]),('s',[(.8,-.04),(.42,.5),(0,1.02)])]),
'Ц':(.88,[('s',[(.1,0),(.05,.5),(.07,.96)]),('s',[(.7,-.03),(.68,.5),(.71,.97)]),('h',[(.02,.95),(.4,.99),(.86,.93)]),('t',[(.84,.92),(.82,1.24)])]),
'Ч':(.76,[('c',[(.06,0),(.08,.35),(.3,.54),(.68,.46)]),('s',[(.7,-.03),(.68,.5),(.7,1.02)])]),
'Ш':(1.02,_SHA),'Щ':(1.12,_SHA[:3]+[('h',[(.02,.97),(.5,1.),(1.1,.92)]),('t',[(1.08,.9),(1.07,1.22)])]),
'Ъ':(.9,[('b',[(-.02,.08),(.36,.02)])]+_sh(_SOFT,.2)),
'Ы':(1.,_SOFT+[('s',[(.92,-.04),(.9,.5),(.93,1.02)])]),'Ь':(.7,_SOFT),
'Э':(.74,[('c',[(0,.14),(.3,-.04),(.7,.25),(.72,.7),(.4,1.02),(-.02,.9)]),('x',[(.2,.52),(.68,.47)])]),
'Ю':(1.22,[('s',[(.1,0),(.06,.5),(.08,1)]),('x',[(.08,.52),(.42,.48)])]+_sh(_O,.38)),
'Я':(.74,[('s',[(.66,-.02),(.66,.5),(.7,1.03)]),('c',[(.7,.04),(.3,0),(.06,.24),(.28,.5),(.68,.53)]),('s',[(.44,.5),(.25,.75),(-.02,1.03)])]),
'!':(.32,[('!',[(.3,-.06),(.21,.35),(.14,.7)]),('d',[(.1,.9),(.06,1.)])]),
'?':(.64,[('c',[(.02,.2),(.3,-.05),(.62,.2),(.3,.5),(.26,.7)]),('d',[(.22,.9),(.2,1)])]),
'.':(.2,[('d',[(.12,.9),(.06,1.)])]),'-':(.5,[('x',[(.02,.54),(.48,.48)])]),' ':(.45,[]),
}
# латиница той же рукой: что не совпало с кириллицей
for a, b in zip('ABCEHKMOPTXY', 'АВСЕНКМОРТХУ'): G[a] = G[b]
G.update({
'D':(.8,[('s',[(.12,0),(.07,.5),(.1,1)]),('c',[(-.02,.05),(.5,-.02),(.8,.4),(.6,.88),(.02,1.)])]),
'F':(.66,[('s',[(.12,.02),(.08,.5),(.1,1.03)]),('b',[(.04,.05),(.35,0),(.68,-.05)]),('x',[(.1,.5),(.54,.44)])]),
'G':(.84,[('c',[(.78,.14),(.5,-.03),(.12,.2),(.03,.62),(.3,1.),(.7,.92),(.8,.6)]),('x',[(.5,.6),(.86,.56)])]),
'I':(.26,[('s',[(.14,-.01),(.11,.5),(.13,1.01)])]),
'J':(.6,[('c',[(.5,-.02),(.52,.45),(.46,.88),(.22,1.02),(-.02,.8)])]),
'L':(.66,[('s',[(.12,-.01),(.07,.5),(.1,.98)]),('h',[(.04,.98),(.35,.99),(.68,.93)])]),
'N':(.82,[('s',[(.1,.02),(.06,.5),(.08,1.02)]),('s',[(.09,.02),(.42,.5),(.74,.98)]),('s',[(.76,-.04),(.74,.5),(.76,1)])]),
'Q':(.88,_O+[('t',[(.5,.72),(.7,.92),(.92,1.1)])]),
'R':(.76,[('s',[(.14,.02),(.09,.5),(.08,1.04)]),('c',[(.02,.1),(.4,-.04),(.7,.14),(.52,.44),(.12,.54)]),('s',[(.34,.5),(.55,.75),(.8,1.03)])]),
'S':(.68,[('c',[(.66,.12),(.36,-.04),(.06,.16),(.16,.42),(.52,.56),(.66,.8),(.36,1.03),(-.02,.86)])]),
'U':(.8,[('c',[(.08,-.01),(.04,.5),(.14,.92),(.42,1.02),(.7,.86),(.76,.45),(.74,-.03)])]),
'V':(.8,[('s',[(.02,0),(.2,.5),(.4,1)]),('s',[(.8,-.04),(.6,.45),(.4,1.02)])]),
'W':(1.14,[('s',[(.02,0),(.14,.5),(.28,1)]),('s',[(.56,.16),(.42,.6),(.28,1)]),('s',[(.56,.16),(.7,.6),(.84,1)]),('s',[(1.14,-.05),(1.,.45),(.85,1.02)])]),
'Z':(.76,[('b',[(.03,.06),(.4,0),(.74,-.01)]),('s',[(.72,.0),(.38,.5),(.04,.97)]),('h',[(.02,.98),(.4,.98),(.8,.92)])]),
'Є':(.74,[('c',[(.74,.14),(.44,-.04),(.04,.25),(.02,.7),(.34,1.02),(.76,.9)]),('x',[(.06,.52),(.54,.47)])]),
'Ґ':(.7,[('s',[(.12,.06),(.08,.5),(.1,1)]),('b',[(.04,.08),(.35,.04),(.66,.03)]),('t',[(.64,.05),(.68,-.2)])]),
}); G['І'] = G['I']; G['¿'] = (G['?'][0], [(r, [(G['?'][0]-x, 1.05-y) for x, y in p]) for r, p in G['?'][1]]); G['¡'] = (G['!'][0], [(r, [(G['!'][0]-x, 1.05-y) for x, y in p]) for r, p in G['!'][1]])
def _bar(b, *st): return G[b][0], G[b][1]+list(st)
G['Ł'] = _bar('L', ('x', [(-.06,.62),(.34,.38)])); G['Đ'] = _bar('D', ('x', [(-.1,.54),(.36,.48)])); G['Ø'] = _bar('O', ('x', [(.1,1.08),(.42,.5),(.78,-.08)]))
# знаки над буквой: точки от середины буквы, высота в долях её роста
_ACC = {'\u0300': [('x',[(-.2,-.36),(.08,-.17)])], '\u0301': [('x',[(-.08,-.17),(.2,-.36)])], '\u0302': [('x',[(-.24,-.15),(0,-.36)]),('x',[(0,-.36),(.24,-.15)])], '\u030c': [('x',[(-.24,-.36),(0,-.16)]),('x',[(0,-.16),(.24,-.36)])], '\u0303': [('x',[(-.26,-.18),(-.1,-.32),(.08,-.2),(.26,-.34)])],
 '\u0308': [('d',[(-.17,-.28),(-.16,-.22)]),('d',[(.17,-.3),(.18,-.24)])], '\u0307': [('d',[(0,-.3),(.01,-.23)])], '\u0306': [('x',[(-.22,-.34),(0,-.17),(.22,-.36)])], '\u0304': [('x',[(-.24,-.22),(.24,-.26)])], '\u030a': [('c',[(0,-.36),(-.12,-.26),(0,-.14),(.12,-.25),(.01,-.36)])], '\u030b': [('x',[(-.16,-.17),(.02,-.36)]),('x',[(.08,-.17),(.27,-.36)])], '\u0327': [('t',[(.02,1.02),(.06,1.16),(-.08,1.26)])], '\u0328': [('t',[(.24,1.),(.14,1.16),(.3,1.24)])], '\u0323': [('d',[(0,1.16),(.01,1.22)])]}
def shape(ch):
    """Рисованная буква или None. Буква со знаком (É, Ą, Ў) собирается из буквы и знака."""
    if ch not in G:
        b, *m = ud.normalize('NFD', ch)
        if not m or b not in G or any(x not in _ACC for x in m): return None
        w, st = G[b]; st = list(st); up = 0.
        for x in m:
            st += [(r, [(w/2+a, c-(up if c < .5 else 0)) for a, c in p]) for r, p in _ACC[x]]; up += .22*(_ACC[x][0][1][0][1] < .5)
        G[ch] = w, st
    return G[ch]
def wide(ch):
    """Ширина буквы в её высотах."""
    return shape(ch)[0] if shape(ch) else 1. if G_.script(ch) in ('hani', 'kana', 'hang') else .75
def _letters(text,boxes,style,w,rot=0,slant=0.,seed=1,wobble=.03,lead=True,shapes=None,Hs=None,energy=1.):
    """альфа-слой (page shape Hs) с рисованными буквами"""
    rg=np.random.default_rng(seed); g={**G,**(shapes or {})}; A=np.zeros(Hs,np.float32); rot=list(rot) if np.iterable(rot) else [rot]*len(text)
    for n,(ch,b,r) in enumerate(zip(text.upper(),boxes,rot)):
        gw,st=g[ch]; b=np.array(b,float); k=w*.45; b=b+[k,k,-k,-k]; sz=np.maximum([b[2]-b[0],b[3]-b[1]],1); c=(b[:2]+b[2:])/2
        t=np.deg2rad(r); R=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
        for role,p in st:
            p=np.array(p,float).copy()
            if lead and n==0 and role=='b':                    # размашистая перекладина первой буквы
                d=p[-1]-p[0]; p=np.vstack([[p[0,0]-.34*gw,p[0,1]+.26],[p[0,0]-.06*gw,p[0,1]+.05],p[1:]+[0,-.02]])
            p=p+rg.normal(0,wobble,p.shape)*[gw,1]; q=p/[gw,1]; q=(q-.5)*sz; q[:,0]-=q[:,1]*slant; q=q@R.T+c
            L=np.linalg.norm(np.diff(q,axis=0),axis=1).sum()
            def put(q,ww,**a):
                np.maximum(A,_stroke(_curve(q),ww,rg,Hs,**a),out=A)
            if style=='brush':
                v=rg.uniform(.9,1.12)*(1 if n else 1.08)
                if role=='d': put(q,w*1.12*v,w0=1.,w1=.72,start='round',end='round',rough=.12,slits=0)
                elif role=='!': put(q,w*v,w0=1.45,w1=.7,start='prong',end='prong',slits=1.5)
                elif role=='b' and lead and n==0: put(q,w*v,w0=.5,w1=1.2,start='round',end='prong')
                elif role=='c': put(q,w*v,w0=rg.uniform(.75,1.05),w1=rg.uniform(.7,.95),mid=.15,start=rg.choice(['round','prong']),end='prong')
                elif role=='t': put(q,w*v*.95,w0=1.,w1=.7,start='round',end='prong',slits=.6)
                else:
                    a,z=(rg.uniform(.85,1.),rg.uniform(1.,1.2)) if rg.random()<.55 else (rg.uniform(1.05,1.2),rg.uniform(.8,.95))
                    put(q,w*v,w0=a,w1=z,start=rg.choice(['round','prong'],p=[.45,.55]),end=rg.choice(['prong','round'],p=[.8,.2]))
            elif style=='ink':                                  # перо: клин, на поперечинах несколько царапин
                if role=='d': put(q,w*1.05,w0=1.1,w1=.7,start='round',end='round',slits=0)
                elif role in 'xbh' and energy>0 and rg.random()<.75*energy:
                    m=int(rg.integers(2,4)); nrm=np.array([-(q[-1]-q[0])[1],(q[-1]-q[0])[0]]); nrm/=np.linalg.norm(nrm)+1e-9
                    for j in range(m):
                        o=(j-(m-1)/2)*w*rg.uniform(.75,1.05); e=q.copy(); e+=nrm*o*np.linspace(.35,1.25,len(q))[:,None]; e[-1]+=(q[-1]-q[0])*rg.uniform(-.22,.12)
                        put(e,w*rg.uniform(.55,.8),w0=1.15,w1=.5,start='round',end='point',slits=0,rough=.08)
                else:
                    a=dict(w0=1.2,w1=.75,start='round',end='point') if rg.random()<.6 else dict(w0=.7,w1=1.2,start='point',end='round')
                    if role=='c': a=dict(w0=.8,w1=.7,mid=.35,start='round',end='point')
                    put(q,w,slits=0,rough=.09,**a)
                    if role in 's!' and energy>0 and rg.random()<.5*energy:   # вторая царапина расходится книзу
                        e=q.copy(); e[-1]+=[rg.choice([-1,1])*w*rg.uniform(.7,1.1),rg.uniform(-.08,.06)*sz[1]]; e[0]+=(q[-1]-q[0])*rg.uniform(.1,.35)
                        put(e,w*.62,w0=.9,w1=.8,start='point',end='point',slits=0)
            elif style == 'marker':                             # гладкий маркер: тонкий вход, жирный круглый конец
                if role=='d': put(q,w*rg.uniform(.95,1.1),start='round',end='round',slits=0,rough=.018)
                else:
                    if len(q)==3 and role in 'sh!': q[1]+=rg.normal(0,.02,2)*sz
                    f=(.5,.95) if role in 'xh' else (.36,1.1); put(q,w,w0=f[0],w1=f[1],mid=.12,start='round',end='round',slits=0,rough=.018)
            else:                                               # ровная ручка: почти одна толщина, круглые концы
                put(q,w*(1.15 if role=='d' else rg.uniform(.92,1.06)),w0=rg.uniform(.92,1.05),w1=rg.uniform(.9,1.05),start='round',end='round',slits=0,rough=.05)
    return A

# ---------- буквы самого художника ----------
def _matte(im,clean,color):
    a=im.astype(float)-clean; b=np.array(color,float)-clean; return np.clip((a*b).sum(2)/np.maximum((b*b).sum(2),900),0,1).astype(np.float32)
def _lift(al,box,poly=None,drop=None,k=8):
    x0,y0,x1,y1=box; a=al[y0:y1,x0:x1].copy()
    a=cv2.copyMakeBorder(a,2,2,2,2,cv2.BORDER_CONSTANT,value=0); a=cv2.resize(a,None,fx=k,fy=k,interpolation=cv2.INTER_CUBIC); a=cv2.GaussianBlur(a,(0,0),k*.22)
    def pm(p):
        z=np.zeros(a.shape,np.uint8); cv2.fillPoly(z,[np.round((np.array(p,float)-[x0-2,y0-2])*k).astype(np.int32)],1); return z>0
    if poly is not None: a[~pm(poly)]=0
    for d in (drop or []): a[pm(d)]=0
    a=np.clip((a-.5)*3.2+.5,0,1); ys,xs=np.where(a>.4); return a[ys.min():ys.max()+1,xs.min():xs.max()+1]
def _stamp(A,piece,box,flip=False,rot=0.,shear=0.,fat=0.):
    """вставить букву в box; fat - утолщить (+) или утоньшить (-) штрих, px страницы"""
    H,W=A.shape; p=piece[:,::-1] if flip else piece; h,w=p.shape; bw,bh=box[2]-box[0],box[3]-box[1]; c=np.array([(box[0]+box[2])/2,(box[1]+box[3])/2]); 
    m=int(max(bw,bh)*.4)+4; X,Y=int(box[0])-m,int(box[1])-m; cw,ch=int(bw)+2*m,int(bh)+2*m; t=np.deg2rad(rot); R=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])@np.array([[1,-shear],[0,1]])@np.diag([bw/w,bh/h])
    M=np.c_[R*SQ,((c-[X,Y])-R@[w/2,h/2])*SQ]; z=cv2.warpAffine(p.astype(np.float32),M,(cw*SQ,ch*SQ),flags=cv2.INTER_LINEAR)
    if fat:
        r=max(1,int(round(abs(fat)*SQ))); e=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,)*2); z=(cv2.dilate if fat>0 else cv2.erode)(z,e)
    z=cv2.resize(z,(cw,ch),interpolation=cv2.INTER_AREA); a0,b0,a1,b1=max(0,X),max(0,Y),min(W,X+cw),min(H,Y+ch)
    np.maximum(A[b0:b1,a0:a1],z[b0-Y:b1-Y,a0-X:a1-X],out=A[b0:b1,a0:a1])

class Lettering:
    """Одна надпись. orig - нетронутая страница, clean - она же после клина, color - цвет букв оригинала.
    Участок букв везде задаётся номером куска из parts() или многоугольником [(x,y),...]."""
    def __init__(self, orig, clean, color):
        self.o, self.HW = orig, orig.shape[:2]; self.m = _matte(orig, clean, color); self.A = np.zeros(self.HW, np.float32); self.lab = {}
    def parts(self, box, thr=60):
        """Разобрать надпись на куски: {номер: бокс}."""
        ps, l = pieces(self.o, box, thr=thr); base = len(self.lab)*100; full = np.zeros(self.HW, int); full[box[1]:box[3], box[0]:box[2]] = l
        self.lab[base//100] = full; return {base+i: b for i, b, a in ps if a > 5}
    def _sel(self, ref, drop=()):
        if np.isscalar(ref): z = cv2.dilate((self.lab[ref//100] == ref % 100).astype(np.uint8), np.ones((3, 3), np.uint8))
        else: z = self._poly(ref)
        for d in drop: z = z*(1-self._poly(d))
        return self.m*z
    def _poly(self, p):
        z = np.zeros(self.HW, np.uint8); cv2.fillPoly(z, [np.round(np.array(p, float)*16).astype(np.int32)], 255, cv2.LINE_AA, 4); return cv2.GaussianBlur(z, (3, 3), .5)/np.float32(255)
    def keep(self, *refs, drop=(), shift=(0, 0)):
        """Оставить буквы художника как есть. drop - что от них отрезать (ножка R -> Р), shift - сдвиг в px."""
        for r in refs:
            a = self._sel(r, drop)
            if any(shift): a = cv2.warpAffine(a, np.float32([[1, 0, shift[0]], [0, 1, shift[1]]]), self.HW[::-1])
            np.maximum(self.A, a, out=self.A)
    def move(self, ref, box, flip=False, rot=0, shear=0, fat=0, drop=()):
        """Перенести букву художника в box. flip - зеркально (R -> Я, N -> И), fat - +-толщина штриха в px."""
        a = self._sel(ref, drop); ys, xs = np.where(a > .2); _stamp(self.A, _lift(a, (max(0, xs.min()-1), max(0, ys.min()-1), xs.max()+2, ys.max()+2)), box, flip, rot, shear, fat)
    def draw(self, text, boxes, style='brush', width=6., rot=0, slant=0., seed=1, lead=False, shapes=None, energy=1.):
        """Нарисовать недостающие буквы. boxes: бокс на букву. lead - размашистая перекладина у первой буквы
        (Т, П, Г, Б, Е). energy (для ink) - сколько лишних царапин: 0 спокойно, 1 крик."""
        np.maximum(self.A, _letters(text, boxes, style, width, rot, slant, seed, .03, lead, shapes, self.HW, energy), out=self.A)
    def line(self, pts, width, seed=1, w0=1., w1=.85, start='round', end='prong', slits=1.):
        """Один штрих кистью: дуга, стойка, перекладина. Концы: round | prong | point."""
        np.maximum(self.A, _stroke(_curve(pts), width, np.random.default_rng(seed), self.HW, w0=w0, w1=w1, start=start, end=end, slits=slits), out=self.A)
    def apply(self, im, color, halo=None):
        """Положить надпись на страницу. halo=(цвет, ширина, сила) - мягкая кайма вокруг."""
        if halo:
            c, w, f = halo; r = max(1, int(round(w*4))); H, W = self.HW; ys, xs = np.where(self.A > .05); p = r//4+3
            y0, y1, x0, x1 = max(0, ys.min()-p), min(H, ys.max()+p), max(0, xs.min()-p), min(W, xs.max()+p)
            z = cv2.resize(self.A[y0:y1, x0:x1], None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC); z = cv2.dilate(z, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*r+1,)*2))
            _blend(im, cv2.resize(z, (int(x1-x0), int(y1-y0)), interpolation=cv2.INTER_AREA).clip(0, 1)*f, int(x0), int(y0), c)
        _blend(im, self.A, 0, 0, color)

def layout(text, box, sizes=None, dy=None, gap=.1):
    """Боксы букв, если снять их с оригинала не с чего. sizes: высоты букв (1 = обычная), dy: сдвиги по вертикали."""
    n = len(text); sizes = sizes or [1.25] + [(.82, .95, .88, 1., .84)[i % 5] for i in range(n-1)]
    dy = dy or [0] + [(.06, -.05, .05, -.05, .02)[i % 5] for i in range(n-1)]; x = 0; b = []
    for ch, s, d in zip(text.upper(), sizes, dy):
        w = G[ch][0]*s*.74+.1; b.append([x, d-s/2, x+w, d+s/2]); x += w+gap
    b = np.array(b); mn = b[:, :2].min(0); mx = b[:, 2:].max(0); k = min((box[2]-box[0])/(mx-mn)[0], (box[3]-box[1])/(mx-mn)[1])
    o = np.array([(box[0]+box[2])/2, (box[1]+box[3])/2]) - (mn+mx)/2*k
    return [tuple(np.r_[r[:2]*k+o, r[2:]*k+o]) for r in b]
