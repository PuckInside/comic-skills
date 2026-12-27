"""Реплика: разметка, ширины, рисование строк и столбцов."""
import re, numpy as np, cv2
from PIL import Image, ImageDraw, features
import core as T, lang as L_
from balloon import Bubble, EL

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

def _even(B, c, r):
    """Срезанный бабл: центр у целого овала, но к срезу текст не прижимаем - меньший зазор не меньше половины большего. r - полуразмеры блока."""
    c = c.copy(); H, W = B.dt.shape; m = B.dt > 0
    for ax in (1, 0):
        x, y = int(np.clip(c[0], 0, W-1)), int(np.clip(c[1], 0, H-1)); v = m[:, x] if ax else m[y]; k = y if ax else x
        if not v[k]: continue
        a = np.where(~v[:k])[0]; b = np.where(~v[k:])[0]; a = a[-1]+1 if len(a) else 0; b = k+b[0] if len(b) else len(v); g, h = c[ax]-r[ax]-a, b-c[ax]-r[ax]
        if g+h > 0 and min(g, h) < (g+h)/3: c[ax] += (g+h)/3-g if g < h else h-(g+h)/3
    return c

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

def turn(B):
    """Бабл для письма столбцами: строка раскладки - это столбец, первый столбец справа."""
    W = B.mask.shape[1]; f = lambda m: m[:, ::-1].T.copy(); V = Bubble(**B.__dict__); V.mask, V.wall, V.full, V.ink = (f(q) for q in (B.mask, B.wall, B.full, B.ink)); V.center = (B.center[1], W-1-B.center[0]); V.src = B
    if getattr(B, 'oval', None) is not None: o = B.oval; V.oval = np.array([o[1], W-1-o[0], o[3], o[2], o[4]])
    return V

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
