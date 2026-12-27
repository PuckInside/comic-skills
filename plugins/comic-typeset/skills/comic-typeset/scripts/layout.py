"""Посадка реплики: силуэт строк повторяет бабл, вокруг остаётся воздух. Числа сняты с хорошего ручного тайпа."""
import math, re
import numpy as np
import core as T, lang as L_
import lettering as X

AIR, AIR_MIN = 2.0, 1.5         # от букв до контура, в высотах заглавной: цель и минимум
WIDE = .64                      # самая длинная строка: не больше этой доли бабла на своей высоте
LEAD = 1.45, 1.58               # шаг строк, в высотах заглавной
HYPHEN = 1.0                    # цена переноса по слогам

def hyphenate(text, lang):
    """Мягкие переносы по слогам: в словах от 6 букв, не меньше двух букв с каждой стороны."""
    if lang in L_.DENSE or L_.SCRIPT.get(lang, 'latn') not in ('latn', 'cyrl', 'grek'): return text
    try:
        d = L_._need('pyphen'); code = d.language_fallback(lang) or next((k for k in d.LANGUAGES if k.startswith(lang)), None)
        if not code: return text
        dic = d.Pyphen(lang=code, left=2, right=3)
    except Exception: return text
    return re.sub(r'[^\W\d_]{6,}', lambda m: _shy(m[0], dic), text)

def _shy(w, dic):
    p = [i for i in dic.positions(w.lower()) if not (i < len(w) and w[i].lower() in 'ьъй')]
    return ''.join(('\u00ad' if i in p else '')+c for i, c in enumerate(w))

class Text:
    """Разобранная реплика с готовыми ширинами."""
    def __init__(self, s, F):
        self.words, self.br = X.parse(s); self.F = F; self.n = len(self.words); self.P = [X.plain([w]).rstrip('-') if w[-1] == 'shy' or 'shy' in w else X.plain([w]) for w in self.words]; self.memo = {}
        q = X._breaks(self.P, self.words); shy = np.array(['shy' in w for w in self.words]); self.q = np.where(shy, HYPHEN, q); self.shy = shy
        if self.n and shy.any():                                                  # кусок до переноса не должен висеть один: «в о-/кеанариум»
            for i in np.flatnonzero(shy):
                if len(re.sub(r'\W', '', self.P[i])) < 3 and 'glue' not in self.words[i]: self.q[i] += .2
        self.full = np.zeros(self.n)                                              # ширина целого слова, от которого этот кусок
        for i in np.flatnonzero(shy):
            a, b = i, i+1
            while a > 0 and shy[a-1] and 'glue' in self.words[a]: a -= 1
            while b < self.n and 'glue' in self.words[b]: b += 1
            self.full[i] = self.w(a, b)
    def w(self, a, b):
        if (a, b) not in self.memo: self.memo[a, b] = self.F.width(X.line(self.words[a:b]))
        return self.memo[a, b]

def _profile(B, F):
    """Ширина бабла на каждой высоте; у срезанного - ширина целого овала для формы, видимая часть для места."""
    L, R = B.ch; H = len(L); ys = np.arange(H); cy = B.center[1]; y = np.flatnonzero(L+R); half = min(cy-y.min(), y.max()-cy) if not B.cut else np.ptp(y)/2; half = max(half, 8.); see = lambda v: np.interp(v, ys, L+R); form, wide = see, float((L+R).max())
    if B.cut and getattr(B, 'oval', None) is not None:
        o = B.oval; half = min(o[3], 1.15*half); wide = 2*o[2]; form = lambda v: wide*np.maximum(0, 1-np.minimum(1, np.abs(v-cy)/o[3])**o[4])**(1/o[4])
    return see, form, wide, half, cy

def candidates(t, B, cap, lead, flat, loud=False):
    """Разбивки на строки, близкие к форме бабла: [(границы, оценка формы)]."""
    see, form, wide, half, cy = _profile(B, t.F); n = t.n; ends = {}; q_ = t.q if loud else np.where(t.shy & (t.full*cap < .7*float(np.max(see(cy)))), 2.4, t.q)      # слово влезает целиком - переносить незачем
    if t.br:
        e = tuple(sorted({0, *t.br, n})); ends[e] = 1
    else:
        total = t.w(0, n)*cap
        for m in range(1, min(n, 11)+1):
            off = (np.arange(m)-(m-1)/2)*lead
            if (m-1)*lead+cap > 2*half: break
            s = min(1., (m*lead/2+.42*lead)/half); g = form(cy+off/s); g = np.ones(m) if flat else np.maximum(g, .25*g.max())/g.max(); room = np.minimum(see(cy+off-cap/2), see(cy+off+cap/2))-(.4 if loud else 1)*cap
            for k in np.linspace(.86, 1.5, 9)*total/g.sum():
                C = np.full((m+1, n+1), 1e9); K = np.zeros((m+1, n+1), int); C[0, 0] = 0
                for i in range(m):
                    for b in range(i+1, n-(m-i-1)+1):
                        for a in range(b-1, i-1, -1):
                            w = t.w(a, b)*cap
                            if w > max(room[i], cap) and b-a > 1: break
                            if C[i, a] >= 1e9: continue
                            d = w/(k*g[i])-1; v = C[i, a]+(1.25 if d > 0 else 1.)*d*d+(.75*q_[b-1] if b < n else 0)+.6*max(0, w-room[i])/cap
                            if v < C[i+1, b]: C[i+1, b] = v; K[i+1, b] = a
                if C[m, n] >= 1e9: continue
                e = [n]
                for i in range(m, 0, -1): e.append(int(K[i, e[-1]]))
                ends[tuple(e[::-1])] = 1
    out = []
    for e in ends:
        w = np.array([t.w(a, b) for a, b in zip(e, e[1:])])*cap; m = len(w); off = (np.arange(m)-(m-1)/2)*lead; bh = (m-1)*lead+cap; s = min(1., (m*lead/2+.42*lead)/half); g = form(cy+off/s); g = np.ones(m) if flat else np.maximum(g, .25*g.max()); k = (w*g).sum()/(g*g).sum(); mx = w.max()
        shape = math.sqrt((((w-k*g)/(k*g.max()))**2).mean())
        saw = sum(max(0, min(w[:i].max(), w[i+1:].max())-w[i]-.05*mx) for i in range(1, m-1))/mx                # ёлочка: строка уже обеих соседок
        prop = abs(math.log(((mx+cap)/(bh+cap))/(1.15*wide/(2*half))))                                            # блок таких же пропорций, как бабл
        edge = 0. if m == 1 else 2.2*max(0, .36-w[-1]/mx)+2.2*max(0, .36-w[0]/mx)
        tri = 1.1*max(0, abs(w[0]-w[-1])/mx-.3) if m > 2 else 0.
        belly = 1.2*max(0, max(w[0], w[-1])/mx-.93) if m > 2 and not flat else 0.                                 # край не длиннее середины
        cut = sum(q_[b-1] for b in e[1:-1]); hy = sum(bool(t.shy[b-1]) for b in e[1:-1]); dots = sum(not re.search(r'\w', ''.join(t.P[a:b])) for a, b in zip(e, e[1:])) if m > 1 else 0; tight = max(0., (w/np.maximum(1, see(cy+off))).max()-(.76 if loud else WIDE))
        out.append((e, 2.4*shape+2.4*saw+.6*max(0, prop-.15)+edge+tri+belly+.8*cut+.5*max(0, hy-1)+4*tight+.5*dots+.03*m))
    return sorted(out, key=lambda r: r[1])[:9]

def fit(t, B, cap, lead, loud=False):
    """Лучшая разбивка при этом размере букв."""
    F = t.F; best = None; deep = float(B.dt.max()); area = max(1., float((B.dt > 0).sum())); need = max(.6*cap, min(AIR*cap, .5*deep)); mn = min(AIR_MIN*cap, .4*deep)
    if loud: need, mn = .6*cap, .3*cap                                            # крик заполняет бабл
    for e, q in candidates(t, B, cap, lead, B.rect or F.vert, loud) or [((0, t.n), 9.)]:
        L = [t.words[a:b] for a, b in zip(e, e[1:])]; g, x, y = X._spot(L, F, B, cap, lead, need, 1.4); off = math.hypot(x-B.center[0], y-B.center[1])/cap
        q += .9*max(0, need-g)/cap+2.5*max(0, mn-g)/cap+.12*off+2.5*max(0, .3-t.w(0, t.n)*cap*lead/area)*(t.n > 2)
        if best is None or q < best['q']:
            see = _profile(B, F)[0]; w = [t.w(a, b)*cap for a, b in zip(e, e[1:])]; part = max(v/max(1, float(see(y+(i-(len(w)-1)/2)*lead))) for i, v in enumerate(w))
            best = dict(q=q, gap=g, air=g/cap, x=x, y=y, lines=L, cap=cap, lead=lead, part=part, need=need, ok=g >= .93*mn and part < (.95 if loud else .8))
    return best

def page(items, cap, lead, low=.87, fixed=()):
    """-> раскладки, общий размер, номер реплики, из-за которой он уменьшен. fixed - реплики с заданной высотой буквы. items: [([варианты текста], Bubble, Font, k)]. Один размер на страницу; k - реплика крупнее или мельче остальных ещё в оригинале."""
    memo = {}; TT = [[Text(v, F) for v in vs] for vs, _, F, _ in items]
    for vs, B, F, z in items: m = B.mask & ~B.wall; B.dt = T._dt(m if m.any() else B.mask); B.ch = X._chords(m if m.any() else B.mask, B.center)
    def one(i, s):
        if (i, s) not in memo:
            _, B, F, z = items[i]; c = cap*s*z; r = []
            for j, t in enumerate(TT[i]): f = fit(t, B, c, (F.step or (lead if z < 1.3*F.k else min(lead, 1.35)))*c, z >= 1.3*F.k); f['q'] += .08*j; f['v'] = j; r.append(f)
            memo[i, s] = min(r, key=lambda f: f['q'])
        return memo[i, s]
    V = [i for i, q in enumerate(items) if q[3] < 1.3*q[2].k and i not in fixed] or list(range(len(items))); S = [round(v, 2) for v in np.arange(1, low-.001, -.03)]
    cost = lambda s: np.mean([min(3., one(i, s)['q']) for i in V])+7*(1-s); k = min(S, key=cost); k = next((s for s in S if s <= k and np.mean([not one(i, s)['ok'] for i in V]) <= .2), k); out = []; blame = max(V, key=lambda i: one(i, 1.)['q']-one(i, k)['q']) if k < .97 else None
    for i in range(len(items)):
        if i in fixed: r = one(i, 1.); r['s'] = 1.; out.append(r); continue
        if i not in V:                                                            # крик: самый крупный размер, при котором форма ещё хороша
            r = min((one(i, round(v, 2)) for v in np.arange(1, min(.95, 1.1/items[i][3]), -.03)), key=lambda f: f['q']+(0 if f['ok'] else 2)-1.6*math.log(f['cap'])); r['s'] = r['cap']/cap/items[i][3]; out.append(r); continue
        r = one(i, k); s = k; end = .78
        while not r['ok'] and s-.03 >= end:                                       # один тесный бабл уменьшается сам, страницу за собой не тянет
            s = round(s-.03, 2); n = one(i, s); r = n if n['ok'] or n['q'] < r['q']-.05 else r
        r['s'] = r['cap']/cap/items[i][3]; out.append(r)
    return out, k, blame
