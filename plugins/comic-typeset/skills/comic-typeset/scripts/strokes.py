"""Мазки самого художника: буквы оригинала разбираются на штрихи (ось, толщина, края, концы, щели), новые буквы складываются из них же."""
import math
import numpy as np, cv2
from scipy.spatial import cKDTree
import typeset as T
EL = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*int(r)+1,)*2)

# буквы, которым из мазков нужен другой рисунок: короткие хвосты, просторная середина
OWN = {'А': (.82, [('s', [(.42, 0), (.22, .5), (0, 1.02)]), ('s', [(.42, 0), (.62, .5), (.82, 1.02)]), ('b', [(.14, .68), (.4, .66), (.68, .67)])]),
       'Г': (.68, [('s', [(.1, .02), (.07, .5), (.09, 1)]), ('b', [(.05, .05), (.3, .02), (.56, .01)])]),
       'Л': (.86, [('s', [(.42, 0), (.24, .5), (0, 1.02)]), ('s', [(.42, 0), (.64, .5), (.86, 1.02)])]),
       'Д': (1., [('s', [(.5, 0), (.36, .45), (.18, .82)]), ('s', [(.48, 0), (.66, .4), (.82, .82)]), ('h', [(0, .84), (.5, .81), (1., .8)]), ('t', [(.05, .84), (.02, 1.08)]), ('t', [(.95, .8), (.98, 1.06)])]),
       'Ц': (.92, [('s', [(.1, 0), (.06, .45), (.07, .88)]), ('s', [(.7, -.03), (.69, .45), (.71, .88)]), ('h', [(.02, .88), (.4, .9), (.9, .86)]), ('t', [(.88, .86), (.87, 1.1)])]),
       'Щ': (1.2, [('s', [(.08, 0), (.05, .45), (.06, .88)]), ('s', [(.52, .02), (.51, .45), (.52, .88)]), ('s', [(.96, -.03), (.95, .45), (.97, .88)]), ('h', [(.01, .88), (.5, .9), (1.18, .86)]), ('t', [(1.16, .86), (1.15, 1.1)])])}

def thin(m):
    """Скелет маски (Zhang-Suen)."""
    a = np.pad(m.astype(np.uint8), 1)
    while True:
        gone = 0
        for k in (0, 1):
            n = [np.roll(a, s, (0, 1)) for s in ((1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1))]; B = sum(q.astype(np.int16) for q in n); C = sum(((n[i] == 0) & (n[(i+1) % 8] == 1)).astype(np.int16) for i in range(8))
            c = (n[0]*n[2]*n[4] == 0) & (n[2]*n[4]*n[6] == 0) if k == 0 else (n[0]*n[2]*n[6] == 0) & (n[0]*n[4]*n[6] == 0); d = (a == 1) & (B >= 2) & (B <= 6) & (C == 1) & c; a[d] = 0; gone += int(d.sum())
        if not gone: return a[1:-1, 1:-1] > 0

def _walk(P):
    """Точки одной ветки скелета по порядку: самый длинный путь от конца к концу; кольцо - целиком, от верхней точки."""
    S = {tuple(p) for p in P.tolist()}; nb = lambda p: [q for q in ((p[0]+i, p[1]+j) for i, j in ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1))) if q in S]
    def far(a, stop=()):
        D = {a: None}; Q = [a]
        for p in Q:
            for q in nb(p):
                if q not in D and q not in stop: D[q] = p; Q.append(q)
        o = [Q[-1]]
        while D[o[-1]] is not None: o.append(D[o[-1]])
        return o
    e = [p for p in S if len(nb(p)) <= 1]
    if e: return np.array(far(far(min(e))[0])), False
    a = min(S); n = nb(a); o = far(n[0], (a,)); return np.array([a, *o[::-1]]), True

def _turn(p, k):
    """Поворот оси в каждой точке, градусы: направление k точек до и k после."""
    n = len(p); i = np.arange(n); a, b = p[i]-p[np.maximum(i-k, 0)], p[np.minimum(i+k, n-1)]-p[i]; t = np.degrees(np.arctan2(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0], (a*b).sum(1))); t[:max(2, k//2)] = 0; t[n-max(2, k//2):] = 0; return t

def split(ink, alpha, w):
    """Штрихи одной или нескольких букв: [dict(p - ось в точках страницы, h - полутолщина вдоль оси, free - свободен ли конец)]."""
    y, x = np.where(ink); q0 = np.array([max(0, x.min()-3), max(0, y.min()-3)]); a = alpha[q0[1]:y.max()+4, q0[0]:x.max()+4].astype(np.float32); z = float(np.clip(12/w, .5, 6)); b = cv2.resize(a, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC if z > 1 else cv2.INTER_AREA)
    W = w*z; m = cv2.GaussianBlur(np.pad(b, 6), (0, 0), .16*W) > .42; m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, EL(max(1, .14*W))); inv = 1-m; n, l, s, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    for i in range(1, n):
        if s[i, 4] < .5*W*W: m[l == i] = 1                                        # щели сухой кисти - не дырки буквы
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 5); k = thin(m); nb = cv2.filter2D(k.astype(np.uint8), -1, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT)*k-k; J = (nb >= 3); nj, jl = cv2.connectedComponents(cv2.dilate(J.astype(np.uint8), np.ones((3, 3), np.uint8)), connectivity=8)
    n, l = cv2.connectedComponents((k & (jl == 0)).astype(np.uint8), connectivity=8); jd = cv2.dilate(np.where(jl > 0, jl, 0).astype(np.float32), np.ones((3, 3), np.float32)).astype(int); E = []; c = {j: np.array(np.where(jl == j)).mean(1) for j in range(1, nj)}
    for i in range(1, n):
        P = np.c_[np.where(l == i)]
        if len(P) < 2: continue
        p, ring = _walk(P); e = [int(jd[tuple(p[0])]), int(jd[tuple(p[-1])])]
        if ring and not any(e): h = int(np.argmax(p[:, 0])); E += [[p[:h+1].astype(float), [-1, -1]], [p[h:][::-1].astype(float), [-1, -1]]]; continue
        if sum(v > 0 for v in e) == 1 and len(p) < .75*W: continue                # отросток от неровного края
        E.append([p.astype(float), e])
    for j in c:                                                                   # вилка на конце мазка: зубцы кисти, а не ветки
        twig = [i for i, (p, e) in enumerate(E) if e.count(j) == 1 and 0 in e and len(p) < 1.5*W]; rest = [i for i, (p, e) in enumerate(E) if j in e and i not in twig]
        if len(twig) > 1 and len(rest) == 1: q = max(twig, key=lambda i: len(E[i][0])); p, e = E[rest[0]]; k_ = e.index(j); e[k_] = 0; E = [v for i, v in enumerate(E) if i not in twig]
        elif twig and len(rest) > 1: E = [v for i, v in enumerate(E) if i not in twig or len(v[0]) > 1.05*W]
    for j in c:                                                                   # в узле ветки, продолжающие друг друга, - один штрих
        while True:
            at = [(i, s) for i, (p, e) in enumerate(E) for s in (0, 1) if e[s] == j]; r = max(3, int(.8*W)); d = {(i, s): (lambda v: v/(np.hypot(*v)+1e-9))((E[i][0][min(r, len(E[i][0])-1)] if s == 0 else E[i][0][-min(r+1, len(E[i][0]))])-c[j]) for i, s in at}
            best = min(((float(d[a]@d[b]), a, b) for n_, a in enumerate(at) for b in at[n_+1:] if a[0] != b[0]), default=(1, 0, 0), key=lambda v: v[0])
            if best[0] > (-.8 if len(at) > 2 else -.5): break
            (i, s), (g, t) = best[1:]; p = E[i][0] if s else E[i][0][::-1]; q = E[g][0] if t == 0 else E[g][0][::-1]; new = [np.vstack([p, c[j][None], q]), [E[i][1][1-s], E[g][1][1-t]]]; E = [v for n_, v in enumerate(E) if n_ not in (i, g)]+[new]
    held = [v for _, e in E for v in e]; out = []; free = lambda v: v == 0 or v > 0 and held.count(v) == 1      # у узла никого не осталось: это конец мазка
    for p, e in E:
        for sm in range(2): p[1:-1] = (p[:-2]+2*p[1:-1]+p[2:])/4 if len(p) > 4 else p[1:-1]
        t = np.abs(_turn(p, max(3, int(.9*W)))); cut = []; u = t.copy()
        while len(u) and u.max() > 62: i = int(u.argmax()); cut.append(i); u[max(0, i-int(1.2*W)):i+int(1.2*W)] = 0      # угол: перо сменило направление
        ends = [0, *sorted(cut), len(p)-1]
        for a_, b_ in zip(ends, ends[1:]):
            g = p[a_:b_+1]
            if len(g) < .8*W: continue
            h = dt[np.clip(g[:, 0].round().astype(int), 0, dt.shape[0]-1), np.clip(g[:, 1].round().astype(int), 0, dt.shape[1]-1)]; mid = np.median(h); h = np.minimum(h, 1.3*mid); nd = np.array([v for v in c.values()]).reshape(-1, 2); jn = (np.hypot(*(g[:, None]-nd[None]).transpose(2, 0, 1)) < .95*W).any(1) if len(nd) else np.zeros(len(g), bool); u_ = np.arange(len(g)); h = np.where(jn, np.interp(u_, u_[~jn], h[~jn]), h) if (~jn).sum() > 3 else h; f = [free(e[0]) and a_ == 0, free(e[1]) and b_ == len(p)-1]
            g = (g[:, ::-1]-6+.5)/z-.5+q0; v = g[-1]-g[0]
            if v[1] < -.35*abs(v[0]) or (abs(v[1]) <= .35*abs(v[0]) and v[0] < 0): g, h, f, jn = g[::-1], h[::-1], f[::-1], jn[::-1]      # все штрихи сверху вниз и слева направо
            L = np.hypot(*np.diff(g, axis=0).T).sum(); out.append(dict(p=g, h=h/z, jn=jn, free=f, L=L, w=2*mid/z))
    return out

def strip(s, alpha, k=4):
    """Развернуть штрих в прямую полосу: вдоль - длина, поперёк - толщина. Соседние штрихи отрезаны."""
    p = s['p']; w = s['w']; e = 1.6*w; j = max(2, min(len(p)-1, int(.8*w/max(.2, s['L']/len(p)))+1)); d0, d1 = p[0]-p[j], p[-1]-p[-1-j]; P = np.vstack([p[0]+d0/(np.hypot(*d0)+1e-9)*e, p, p[-1]+d1/(np.hypot(*d1)+1e-9)*e]); t = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]; n = max(8, int(t[-1]*k)); u = np.linspace(0, t[-1], n); C = np.c_[np.interp(u, t, P[:, 0]), np.interp(u, t, P[:, 1])]
    G = np.gradient(C, axis=0); f = max(1, int(.5*w*k)); G = np.c_[[np.convolve(np.pad(G[:, i], f, 'edge'), np.ones(2*f+1)/(2*f+1), 'valid') for i in (0, 1)]].T; G /= np.hypot(*G.T)[:, None]+1e-9; m = int(1.4*w*k); v = np.arange(-m, m+1)/k
    X = (C[:, :1]-G[:, 1:]*v).astype(np.float32); Y = (C[:, 1:]+G[:, :1]*v).astype(np.float32); A = cv2.remap(alpha.astype(np.float32), X, Y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT); A = np.clip((A-.5)*2.4+.5, 0, 1)
    us = u-e; h = np.interp(us, np.linspace(0, s['L'], len(s['h'])), s['h']); hw = np.where(np.interp(us, np.linspace(0, s['L'], len(s['h'])), s['jn'].astype(float)) > .3, h*1.02, h*1.22+.7)      # у перекладины отрезать её остаток
    for side, d in ((0, -us), (1, us-s['L'])):                                    # за концом оси: свободный - как нарисован, упёртый в соседа - скруглить
        o = d > 0; hw[o] = hw[o] if s['free'][side] else np.sqrt(np.maximum(0, (.95*h[o])**2-d[o]**2))
    A = A*np.clip((hw[:, None]-np.abs(v)[None])*2+.5, 0, 1); n, l, st, _ = cv2.connectedComponentsWithStats((A > .3).astype(np.uint8), connectivity=8)
    if n > 2: big = st[1:, 4].max(); A = A*~np.isin(l, [i for i in range(1, n) if st[i, 4] < .04*big])
    r = A[(us > .15*s['L']) & (us < .85*s['L'])]; s.update(A=A, k=k, e=e, m=m, full=float((r.max(1) > .5).mean()) if len(r) else 0., ink=float(r.sum(1).mean()/k) if len(r) else s['w']); return s

def rough(cells, alpha, w):
    """Кисть или ровный фломастер: сколько буквы теряют, если убрать всё тоньше основного штриха (острые концы, щели, волоски), и как гуляет толщина. Фломастер до .075, кисть от .09."""
    V = []
    for m, b in cells:
        q = np.s_[max(0, b[1]-3):b[3]+3, max(0, b[0]-3):b[2]+3]; a = (alpha[q]*(cv2.dilate(m[q].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)).astype(np.float32); z = float(np.clip(24/max(1., w), .5, 4)); a = np.pad(cv2.resize(a, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC) > .5, 8)
        r = cv2.distanceTransform(a.astype(np.uint8), cv2.DIST_L2, 5)[thin(a)]
        if r.size > 19: R0 = float(np.median(r)); o = cv2.morphologyEx(a.astype(np.uint8), cv2.MORPH_OPEN, EL(max(1, round(.75*R0)))); V.append((1-o.sum()/a.sum()+.06*float(np.ptp(np.percentile(r, (25, 75))))/R0, a.sum()/z/z))
    return float(np.average([v for v, _ in V], weights=[g for _, g in V])) if V else 0.

def level(cells, raw, cap):
    """Строчные буквы оригинала: у «u», «l» и «p» разный рост, и перевод заглавными по таким клеткам скачет. Рост и линия берутся по слову целиком: наклон, при котором строка самая низкая, минус хвосты под строкой."""
    if sum(c.islower() for c in raw) < 2 or not cells: return cells
    y, x = np.where(np.any([m for m, _ in cells], 0)); x0, x1 = x.min(), x.max(); P = np.c_[x, y].astype(float); c = P.mean(0); P -= c
    if np.ptp(y) > 1.2*np.ptp(x): return cells
    ext = lambda Q: np.percentile(Q, (1.5, 98.5)); best = min((float(np.ptp(ext(P[:, 1]-t*P[:, 0])))*math.cos(math.atan(t))+.12*abs(t)*np.ptp(y), t) for t in np.linspace(-.7, .7, 57)); t = best[1]; v = P[:, 1]-t*P[:, 0]; W = np.ptp(P[:, 0]); L, R = [np.ptp(ext(v[g])) if g.sum() > 9 else 1 for g in (P[:, 0] < P[:, 0].min()+W/3, P[:, 0] > P[:, 0].max()-W/3)]
    z = max(1, round(len(raw)/3)); rise = lambda q: (1. if any(not c.islower() or c in 'bdfhklt' for c in q) else .68)+(.28 if any(c in 'gjpqy' for c in q) else 0); L, R = L/rise(raw[:z]), R/rise(raw[-z:])
    if max(L, R) > 1.45*min(L, R): return cells                                   # слово растёт или убывает: рост ведёт дорожка букв
    a, b = ext(v); up = 1. if any(not q.islower() or q in 'bdfhklt' for q in raw if q.isalpha()) else .68; dn = .28 if any(q in 'gjpqy' for q in raw) else 0.; k = (b-a)/(up+.35*dn) if up == 1 else 1.1*(b-a)/(up+dn); base = b-.3*dn*k;      # хвосты под строкой заглавным не нужны, место под ними идёт в рост
    n = max(2, len(raw)); e = np.linspace(x0, x1+1, n+1)
    return [(cells[0][0] if i else np.any([m for m, _ in cells], 0), (int(e[i]), int(round(c[1]+t*((e[i]+e[i+1])/2-c[0])+base-k)), int(e[i+1]), int(round(c[1]+t*((e[i]+e[i+1])/2-c[0])+base)))) for i in range(n)]

def pen(cells, alpha, w):
    """Толщина ровного фломастера: середина толщины вдоль осей всех букв."""
    R = []
    for m, b in cells:
        q = np.s_[max(0, b[1]-3):b[3]+3, max(0, b[0]-3):b[2]+3]; a = (alpha[q]*(cv2.dilate(m[q].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)).astype(np.float32); a = np.pad(cv2.resize(a, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC) > .5, 8); r = cv2.distanceTransform(a.astype(np.uint8), cv2.DIST_L2, 5)[thin(a)]
        if r.size > 19: R.append(r)
    return float(np.median(np.concatenate(R))/2) if R else w

def library(cells, alpha, w):
    """Все мазки слова. cells - [(маска, бокс)] букв оригинала."""
    R = []; dots = []; w0 = w
    for _ in range(3):                                                            # толщина - площадь букв на длину их оси: у жирных рваных букв медиана занижена
        L_ = S_ = 0
        for m, b in cells:
            f = min(1., 7/w); q = cv2.resize(m[b[1]:b[3], b[0]:b[2]].astype(np.float32), None, fx=f, fy=f, interpolation=cv2.INTER_AREA); q = np.pad(q, 4); q = cv2.GaussianBlur(q, (0, 0), max(.4, .16*w*f)) > .45; L_ += (thin(q).sum()*1.1+.8*w*f)/f; S_ += m.sum()
        w = float(np.clip(S_/max(1, L_), .7*w0, 3.5*w0))
    for m, b in cells:
        a = alpha*(cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0); H = b[3]-b[1]; n, l, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8); big = st[1:, 4].max()
        for i in range(1, n):
            if st[i, 4] < 6: continue
            if max(st[i, 2], st[i, 3]) < 1.9*w and st[i, 4] > .25*w*w and st[i, 4] < .5*big: dots.append((l == i, tuple(st[i, :2])+(st[i, 0]+st[i, 2], st[i, 1]+st[i, 3]), H)); continue
            for s in split(l == i, a, w):
                if s['L'] > 1.1*w and .3*w < s['w'] < 2.6*w:
                    s = strip(s, a)
                    if s['full'] > .8: v = s['p'][-1]-s['p'][0]; c = s['p'][len(s['p'])//2]-(s['p'][0]+s['p'][-1])/2; s.update(H=H, ang=math.degrees(math.atan2(v[1], v[0])), bow=float((v[0]*c[1]-v[1]*c[0])/(np.hypot(*v)**2+1e-9)), used=0); R.append(s)
    a = np.array([s['ink']*s['L'] for s in R]); o = np.argsort([s['ink'] for s in R]) if R else []; w = max(w, .9*R[o[np.searchsorted(np.cumsum(a[o]), a.sum()/2)]]['ink']) if R else w      # щели и штриховка занижают среднее
    fat = [s for s in R if s['ink'] > .45*w]; return fat if len(fat) > 1 else R, dots, w      # волоски и штриховка рядом - не мазки букв

def lay(shape, q, s, w, flip=False, free=(True, True)):
    """Положить мазок s вдоль пути q толщиной w: концы не тянутся, растягивается только середина."""
    SQ = 3 if w < 14 else 2 if w < 40 else 1; H, W = shape; k = w/s['w']; e = s['e']*k; j = max(2, len(q)//9); d0, d1 = q[0]-q[j], q[-1]-q[-1-j]; P = np.vstack([q[0]+d0/(np.hypot(*d0)+1e-9)*e, q, q[-1]+d1/(np.hypot(*d1)+1e-9)*e]); t = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]; n = max(40, int(t[-1]*4)); u = np.linspace(0, t[-1], n); C = np.c_[np.interp(u, t, P[:, 0]), np.interp(u, t, P[:, 1])]; L = t[-1]-2*e
    mg = 1.5*w+2; x0, y0 = np.maximum(0, np.floor(C.min(0)-mg)).astype(int); x1, y1 = np.minimum([W, H], np.ceil(C.max(0)+mg)).astype(int); out = np.zeros((H, W), np.float32)
    if x1 <= x0 or y1 <= y0: return out
    X, Y = np.meshgrid((np.arange((x1-x0)*SQ)+.5)/SQ+x0-.5, (np.arange((y1-y0)*SQ)+.5)/SQ+y0-.5); near = np.zeros(X.shape, np.uint8); cv2.polylines(near, [((C-[x0, y0]+.5)*SQ).round().astype(np.int32)], False, 1, int(3.1*w*SQ)+3); near = near > 0; xy = np.c_[X[near], Y[near]]; G = np.gradient(C, axis=0); f = max(1, int(.4*w*4)); G = np.c_[[np.convolve(np.pad(G[:, i], f, 'edge'), np.ones(2*f+1)/(2*f+1), 'valid') for i in (0, 1)]].T; G /= np.hypot(*G.T)[:, None]+1e-9
    d, i = cKDTree(C).query(xy, distance_upper_bound=1.5*w+1); ok = np.isfinite(d); i = np.where(ok, i, 0); r = xy-C[i]; v = (r[:, 1]*G[i, 0]-r[:, 0]*G[i, 1])/k; s_ = (u[i]+(r*G[i]).sum(1)-e)/k; Ls, Lt = s['L'], L/k; c = min(1.3*s['w'], .42*Ls, .42*Lt)      # концы длиной c берутся как есть
    z = np.where(s_ < c, s_, np.where(s_ > Lt-c, s_-Lt+Ls, c+(s_-c)*(Ls-2*c)/max(1e-6, Lt-2*c))); z = Ls-z if flip else z; v = -v if flip else v
    full = lambda t, d=0.: (lambda o: (o.__setitem__(near, t), o)[1])(np.full(X.shape, d, np.float32)); a = cv2.remap(s['A'], full(v*s['k']+s['m'], -9), full((z+s['e'])*s['k'], -9), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)*full(ok)
    for side, d in ((0, -s_), (1, s_-Lt)):                                        # конец, упёртый в соседний штрих, закругляется и не торчит за него
        if not free[side]: a = a*full(np.clip((.5*s['w']-np.hypot(np.maximum(d+.15*s['w'], 0), np.where(d > -.15*s['w'], v, 0)))*k+.5, 0, 1))
    out[y0:y1, x0:x1] = cv2.resize(a, (int(x1-x0), int(y1-y0)), interpolation=cv2.INTER_AREA); return out

def smooth(shape, q, w):
    """Штрих ровного фломастера: одна толщина, круглые концы."""
    A = np.zeros(shape, np.float32); H, W = shape; m = int(w)+3; (x0, y0), (x1, y1) = np.maximum(np.floor(q.min(0))-m, 0).astype(int), np.minimum(np.ceil(q.max(0))+m, [W, H]).astype(int)
    if x1 <= x0 or y1 <= y0: return A
    X, Y = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1)); t = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]; u = np.linspace(0, t[-1], max(2, int(t[-1]*4))); C = np.c_[np.interp(u, t, q[:, 0]), np.interp(u, t, q[:, 1])]; A[y0:y1, x0:x1] = np.clip(w/2-cKDTree(C).query(np.c_[X.ravel(), Y.ravel()])[0]+.5, 0, 1).reshape(X.shape); return A

def pick(R, q, H, w, free=(True, True)):
    """Самый подходящий мазок: тот же наклон, близкая длина и изгиб, свободные концы там, где они видны."""
    v = q[-1]-q[0]; L = np.hypot(*np.diff(q, axis=0).T).sum(); ang = math.degrees(math.atan2(v[1], v[0])); c = q[len(q)//2]-(q[0]+q[-1])/2; bow = float((v[0]*c[1]-v[1]*c[0])/(np.hypot(*v)**2+1e-9)); best = None
    for s in R:
        k = float(np.clip(H/s['H'], .5, 2)); d = (ang-s['ang']+180) % 360-180; flip = abs(d) > 90; d = abs(d) if not flip else 180-abs(d); g = L/max(1e-6, s['L']*k); b = s['bow']*(1 if not flip else -1); fr = s['free'][::-1] if flip else s['free']
        cost = d/32+(d > 40)+.55*abs(math.log(g))*(1.6 if g > 1.7 else 1)+1.3*abs(b-bow)+.3*sum(a and not f for a, f in zip(free, fr))+.22*s['used']+1.1*abs(math.log(max(.1, s['ink'])/w))+(.25 if flip else 0)
        if best is None or cost < best[0]: best = (cost, s, flip, k)
    best[1]['used'] += 1; return best

def like(m, b, ch, tilt=0., w=3.):
    """Похожа ли вырезанная клетка на букву ch: нет ли в ней куска соседней и на месте ли все штрихи."""
    g = {**T.G, **OWN}.get(ch)
    if g is None: return True
    H, W = b[3]-b[1], b[2]-b[0]; f = 40/H; a = cv2.resize(m[b[1]:b[3], b[0]:b[2]].astype(np.float32), None, fx=f, fy=f, interpolation=cv2.INTER_AREA) > .5; Y, X = np.where(a)
    if len(X) < 20: return False
    k = .5*w*f; hh, ww = a.shape; best = 9.
    for sl in {0., float(np.clip(tilt, -.5, .5)), float(np.clip(tilt, -.5, .5))/2}:
        P = np.vstack([T._curve(p, 24) for r, p in g[1]])/[g[0], 1]-.5; P[:, 0] = P[:, 0]*max(4, ww-2*k-abs(sl)*hh)/1.-P[:, 1]*sl*hh; P[:, 1] *= hh-2*k; P += [ww/2, hh/2]; Q = np.c_[X, Y]+.5; far = np.maximum(cKDTree(P).query(Q)[0]-k, 0)/40; gap = np.maximum(cKDTree(Q).query(P)[0], 0)/40; best = min(best, float(np.mean(far))+float(np.mean(gap))+.5*float(np.percentile(far, 95)))
    like.last = best; return best < LIKE
LIKE = .16

def _track(cells, th0=None):
    """Дорожка оригинала: линия слова, рост букв вдоль неё, живой разброс. Возвращает (идёт ли слово вниз, угол, рост(x), центр(x), габариты)."""
    B = np.array([b for _, b in cells], float); hs = B[:, 3]-B[:, 1]; big = B[hs > .35*np.median(hs)]; x0, y0, x1, y1 = B[:, 0].min(), B[:, 1].min(), B[:, 2].max(), B[:, 3].max(); cx, cy, h = (big[:, 0]+big[:, 2])/2, (big[:, 1]+big[:, 3])/2, big[:, 3]-big[:, 1]
    if y1-y0 > 1.8*(x1-x0) or len(cells) > 1 and ( len(big) > 1 and y1-y0 > .8*(x1-x0) and np.ptp(cy) > .85*np.ptp(cx) and np.ptp(cy) > .9*np.median(h)):      # буквы одна под другой, отвесно или лесенкой: стоят прямо
        Y, X = np.where(np.any([m for m, _ in cells], 0)); k, b = np.polyfit(cy, cx, 1) if len(big) > 1 else np.polyfit(Y, X, 1) if len(Y) > 9 else (0, 0); k = float(np.clip(k, -1.2, 1.2)); b = X.mean()-k*Y.mean(); return True, 0., (lambda n: max(.86*(y1-y0)/n, min(float(np.median(h)), 1.2*(y1-y0)/n))), (lambda v: k*v+b), (x0, y0, x1, y1)
    if len(big) < 2: return False, 0., (lambda u: float(h[0])), (lambda u: float(cy[0])), (x0, y0, x1, y1)
    k, b = np.polyfit(cx, cy, 1); th = math.atan(k); a = min(abs(th), .6); wd = np.median((big[:, 2]-big[:, 0])/h)*h; h = np.maximum((h*math.cos(a)-wd*math.sin(a))/math.cos(2*a), .55*h) if a > .2 else h      # у повёрнутой буквы бокс выше самой буквы
    h = np.clip(h, .5*np.median(h), 1.9*np.median(h)); kh, bh = np.polyfit(cx, h, 1) if len(big) > 2 else (0, h.mean()); o = np.argsort(cx); lo, hi = h.min(), h.max()
    H = lambda u: float(np.clip(.6*np.clip(kh*u+bh, lo, hi)+.4*np.interp(u, cx[o], h[o]), lo, hi)); Y = lambda u: float(.6*(k*u+b)+.4*np.interp(u, cx[o], cy[o])) if cx[o][0] <= u <= cx[o][-1] else float(k*u+b+.4*np.interp(u, cx[o], (cy-k*cx-b)[o])); return False, th, H, Y, (x0, y0, x1, y1)

def word(shape, text, cells, lib, w, tilt=0., own=None, seed=1, size=1., slant=None, rot=None, jitter=2., shapes=None):
    """Слово мазками художника по дорожке оригинала. own(буква, рост) -> готовая буква художника (альфа, рост её строки) или None. lib=None - ровный фломастер: гладкий штрих одной толщины."""
    jitter = min(jitter, .7) if not lib else jitter
    R, dots = lib or ((), ()); even = not lib; rg = np.random.default_rng(seed); TB = {**T.G, **OWN, **(shapes or {})}; up, th, H, Y, (x0, y0, x1, y1) = _track(cells); T_ = []; sp = []
    for c in text:
        if c != ' ': T_.append(c); sp.append(0.)
        elif sp: sp[-1] = .4
    n = len(T_); th = math.radians(rot) if rot is not None else th; sl = float(np.clip(tilt-math.tan(th), -.2, .45)) if slant is None else slant; lo, hi = (y0, y1) if up else (x0, x1); m = (np.arange(n)+.5)/n; tj = np.radians(rg.normal(0, jitter, n)); wob = [rg.normal(0, .004 if even else .016, (len(TB[c][1]), 9, 2)) for c in T_]; oy = rg.normal(0, .008 if even else .02, n)
    h0 = [H(n) if up else H(lo+(hi-lo)*q) for q in m]; big = [b for _, b in cells if b[3]-b[1] > .4*max(b[3]-b[1] for _, b in cells)]; tall = 1. if up else float(np.clip(np.median([(b[3]-b[1])/H((b[0]+b[2])/2) for b in big]), 1, 1.6))      # у букв на косой строке бокс выше роста: целая буква берётся по боксу
    kept = [own(c, h*tall, max(TB[c][0]*(h-w)+w, 1)) if own else None for c, h in zip(T_, h0)]; gw = np.array([TB[c][0] if g is None else max(.05, (g[0].shape[1]*g[1]-w)/max(1, h-w)) for c, g, h in zip(T_, kept, h0)]); fix = np.array([g is not None for g in kept])
    pts = {c: [np.array(p, float) for _, p in TB[c][1]] for c in T_}; free = lambda c, i, z: not any(np.hypot(*(z-o)) < .12 for j, p in enumerate(pts[c]) if j != i for o in T._curve(p, 24))
    def place(sq, z, at):                                                         # оси штрихов всех букв на странице
        hs = np.array([H(n) if up else H(lo+(hi-lo)*q) for q in m])*z; ws = gw*np.maximum(hs-w, 1)*np.where(fix, np.clip(sq, .85, 1.18), sq)+w; gp = (.05+np.array(sp))*hs*min(1, sq)+.3*w; cs = 1. if up else math.cos(th); ws = np.minimum(ws, min(1.25*(x1-x0), 1.3*hs.max())) if up else ws
        st = (y1-y0)/n*z*(1+np.array(sp)) if up else (ws+gp)*cs; u = np.cumsum(st)-st/2; u += (lo+hi)/2-(u[0]-st[0]/2+u[-1]+st[-1]/2)/2; out = []
        for i, c in enumerate(T_):
            X, Y_ = (Y(u[i]), u[i]) if up else (u[i], Y(u[i])); a = th+tj[i]; M = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]); L = []
            for j, p in enumerate(pts[c]): q = ((p+wob[i][j][:len(p)]*[TB[c][0], 1])/[TB[c][0], 1]-.5)*[max(1, ws[i]-w), max(1, hs[i]-w)]; q[:, 0] -= q[:, 1]*sl; L.append(q@M.T+[X, Y_+oy[i]*hs[i]]+at)
            out.append((c, L, hs[i], ws[i]))
        return out
    def ext(P): a = np.vstack([q for _, L, _, _ in P for q in L]); return np.r_[a.min(0)-w/2, a.max(0)+w/2]
    sq, z, at = 1., size, np.zeros(2); slim = .48 if even else .6
    for _ in range(6):
        e = ext(place(sq, z, at))
        if not up: sq = float(np.clip(sq*(x1-x0)*size/max(1, e[2]-e[0]), slim, 1.55))
        z = float(np.clip(z*min(1., 1.06*(y1-y0)*size/max(1, e[3]-e[1]), 1.12*(x1-x0)*size/max(1, e[2]-e[0]) if up or sq < slim+.02 else 1.), .4*size, size)); e = ext(place(sq, z, at)); at = at+[(x0+x1)/2-(e[0]+e[2])/2, (y0+y1)/2-(e[1]+e[3])/2]
    P = place(sq, z, at); e = ext(P); A = np.zeros(shape, np.float32); md = np.median([h for _, _, h, _ in P]); reused = []; word.wide = (e[3]-e[1])/(y1-y0) if up else (e[2]-e[0])/(x1-x0)
    for i, (c, L, h, wd) in enumerate(P):
        g = kept[i]; ctr = (np.vstack(L).min(0)+np.vstack(L).max(0))/2
        if g is not None: a, f = g; hh, ww = a.shape; f *= h/h0[i]; fx = wd/2; fx = float(np.clip(fx, .85*ww*f/2, 1.18*ww*f/2)); T._stamp(A, T._lift(a, (0, 0, ww, hh)), (ctr[0]-fx, ctr[1]-hh*f/2, ctr[0]+fx, ctr[1]+hh*f/2)); reused.append(c); continue
        st = TB[c][1]; sw = w*float(np.clip(h/md, .6, 1.5))**.5*min(1., max(.62, .27*wd/max(1, w)/max(1, sum(r == 's' for r, _ in st)*.42)))
        for j, ((role, p), q) in enumerate(zip(st, L)):
            if even: A = np.maximum(A, smooth(shape, T._curve(q, 80) if role != 'd' else q.mean(0)[None], sw*(1.3 if role == 'd' else 1.))); continue
            if role == 'd':
                if dots: a, o, h0 = dots[int(rg.integers(len(dots)))]; f = float(np.clip(h/h0, .6, 1.6)); u = q.mean(0); rx, ry = (o[2]-o[0])*f/2, (o[3]-o[1])*f/2; T._stamp(A, T._lift(a.astype(np.float32), (max(0, o[0]-1), max(0, o[1]-1), o[2]+1, o[3]+1)), (u[0]-rx, u[1]-ry, u[0]+rx, u[1]+ry))
                else: A = np.maximum(A, T._stroke(T._curve(q), 1.1*sw, rg, shape, slits=0, end='round'))
                continue
            fr = (free(c, j, pts[c][j][0]), free(c, j, pts[c][j][-1])); q = T._curve(q, 80); _, s, flip, k = pick(R, q, h, w, fr); A = np.maximum(A, lay(shape, q, s, sw*float(np.clip(s['ink']/w, .85, 1.2))*float(np.clip(s['w']/max(.1, s['ink']), 1, 1.5)), flip, free=fr))
    return A, reused
