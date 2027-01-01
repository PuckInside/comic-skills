"""Файл страницы, шрифты, смешивание."""
import os, re, sys, tempfile, unicodedata as ud
import numpy as np, cv2
from PIL import Image, ImageFont
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lang as G_

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'assets')
SS = 8
_fc = {}

def load(path):
    s = Image.open(path)
    from PIL import ImageOps
    meta = {k: s.info[k] for k in ('icc_profile', 'dpi') if s.info.get(k)}
    return np.array(ImageOps.exif_transpose(s).convert('RGB')), meta

def save(im, path, meta=None):
    Image.fromarray(im).save(path, **(meta or {}))

def fill_smooth(im, mask, unknown=None):
    """Гладкое заполнение: небо, градиент, стена."""
    un = mask if unknown is None else unknown; ys, xs = np.where(mask); p = 12; H, W = mask.shape
    y0, y1, x0, x1 = max(0, ys.min()-p), min(H, ys.max()+p+1), max(0, xs.min()-p), min(W, xs.max()+p+1); c = im[y0:y1, x0:x1]; u = un[y0:y1, x0:x1]; m = mask[y0:y1, x0:x1]
    w = (~u).astype(np.float32); f = c.astype(np.float32)*w[..., None]; out = np.zeros_like(f); todo = np.ones(u.shape, bool)
    for s in (2, 4, 7, 12, 20, 40):
        a = cv2.GaussianBlur(f, (0, 0), s); b = cv2.GaussianBlur(w, (0, 0), s); g = todo & (b > .12); out[g] = a[g]/b[g][:, None]; todo &= ~g
    out = np.where(u[..., None], out, c); q = cv2.GaussianBlur(out.astype(np.float32), (0, 0), 1.5); c[m] = np.clip(q[m]+.5, 0, 255).astype(np.uint8)

def _dir(n):
    """Папка шрифта Fontsource; скачивается из npm один раз."""
    d = os.path.join(tempfile.gettempdir(), 'fontsource', n)
    if not os.path.isdir(os.path.join(d, 'package')):
        import subprocess, shutil
        os.makedirs(d, exist_ok=True); q = subprocess.run(['npm', 'pack', f'@fontsource/{n}', '--silent'], cwd=d, capture_output=True)
        q = q if q.returncode else subprocess.run('tar xzf *.tgz && rm -f *.tgz', cwd=d, shell=True, capture_output=True)
        if q.returncode: shutil.rmtree(d, True); raise RuntimeError(f'шрифт {n} не скачался: возьми hand или путь к .ttf')
    return d

# Ошибка в самом файле шрифта: у жирного Comic Relief место под «ю» и «о» уже самих букв, и следующий знак ложится поверх; у остальных просвет заметно меньше, чем в обычном начертании.
ADVANCE = {'comic-relief-cyrillic-700-normal.woff2': {'ю': 1853, 'о': 1328, 'в': 1053, 'р': 1115, 'ы': 1648, 'Г': 1172, 'Е': 1302, 'Ё': 1302, 'Э': 1355}}

def _ttf(src):
    """woff2 -> ttf во временной папке. -> (путь, какие буквы есть)"""
    if src not in _fc:
        from fontTools.ttLib import TTFont
        try: import brotli                                                      # без него шрифты woff2 не открываются
        except ImportError:
            import subprocess, sys, importlib; subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--break-system-packages', 'brotli'], check=True, capture_output=True); importlib.invalidate_caches(); sys.modules.pop('fontTools.ttLib.woff2', None)
        o = src
        if src.endswith('.woff2'):                                                # распаковка иероглифов долгая - храним готовое
            import hashlib; fix = ADVANCE.get(os.path.basename(src), {}); o = os.path.join(tempfile.gettempdir(), 'fontsource', '_ttf', hashlib.md5(f'{src}{os.path.getmtime(src)}{fix or str()}'.encode()).hexdigest()+'.ttf')
            if not os.path.exists(o): os.makedirs(os.path.dirname(o), exist_ok=True); t = TTFont(src, recalcBBoxes=False, recalcTimestamp=False); t.flavor = None; t['hmtx'].metrics.update({t.getBestCmap()[ord(c)]: (w, t['hmtx'][t.getBestCmap()[ord(c)]][1]) for c, w in fix.items()}); q = f'{o}.{os.getpid()}'; t.save(q); os.replace(q, o)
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
