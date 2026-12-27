"""Рисованный звук: буквы вписываются между линией верха и линией низа, которые Клод снял с оригинала."""
import math, numpy as np, cv2
from PIL import Image, ImageDraw
import core as T, lang as L_

S = 4
def along(P, t):
    """Точка на ломаной: t=0 начало, 1 конец; за концами - по касательной."""
    P = np.float64(P); d = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]; n = d[-1]; s = np.asarray(t, float)*n; o = np.stack([np.interp(s, d, P[:, 0]), np.interp(s, d, P[:, 1])], -1)
    a, b = (P[1]-P[0])/max(1e-6, d[1]), (P[-1]-P[-2])/max(1e-6, d[-1]-d[-2]); return o+np.minimum(s, 0)[..., None]*a+np.maximum(s-n, 0)[..., None]*b

_g = {}
def glyph(ch, font, cut, fat=0.):
    """Контуры знака: x в высотах заглавной от левого края чернил, y: 0 - верх заглавной, 1 - линия строки. -> (контуры, ширина). cut - насколько рублёный контур, fat - утолщение стоек."""
    k = ch, font, cut, fat, T.LANG
    if k not in _g:
        N = 400; F = T._font(font, N); ref = L_.ref(T.LANG)[0]; q = F.pick(ref).getbbox(ref, anchor='ls'); cap = -q[1] if ref in 'НH' else q[3]-q[1]; low = 0 if ref in 'НH' else q[3]; w = int(F.getlength(ch, L_.rtl(T.LANG)))+2*N; a = Image.new('L', (w, 3*N)); d = ImageDraw.Draw(a); u = N
        for f, s, r in F.runs(ch, L_.rtl(T.LANG)): d.text((u, 2*N), s, font=f, fill=255, anchor='ls', direction=r); u += f.getlength(s, direction=r)
        a = (np.array(a) > 127).astype(np.uint8); a = cv2.dilate(a, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*int(fat*cap/2)+1, 2*int(fat*cap/8)+1))) if fat else a
        C, _ = cv2.findContours(a, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE); x0 = min(c[:, 0, 0].min() for c in C); x1 = max(c[:, 0, 0].max() for c in C); O = []
        for c in C:
            c = cv2.approxPolyDP(c, max(1., cut*cap), True)[:, 0] if len(c) > 12 else c[:, 0]
            if len(c) > 2: O.append(np.c_[(c[:, 0]-x0)/cap, (c[:, 1]-(2*N+low-cap))/cap])
        _g[k] = O, (x1-x0)/cap
    return _g[k]

def dense(p, step=.05):
    o = []
    for a, b in zip(p, np.roll(p, -1, 0)): n = max(1, int(math.hypot(*(b-a))/step)); o.append(a+(b-a)*np.linspace(0, 1, n, endpoint=False)[:, None])
    return np.concatenate(o)

def _signs(word):
    if L_.SCRIPT.get(T.LANG, 'latn') in L_.JOINED: return [word]                  # слитное письмо рисуется словом
    return list(word)[::-1] if L_.rtl(T.LANG) else list(word)

def _gaps(signs, gap):
    """Зазор перед каждым знаком. «!» и «?» отходят от буквы дальше, иначе в тесном месте обводки слипаются."""
    o = [0.]
    for a, b in zip(signs, signs[1:]): p, q = a in '!?¡¿', b in '!?¡¿'; o.append(max(gap, .14 if p and q else .36 if p or q else 0))
    return o

def draw(shape, word, top, bot, seed=1, font='hand:800', rough=1., cut=.035, gap=.08, line=None, stretch=1.7):
    """-> (покрытие букв, доля контура) 0..1. rough - неровность: 0 - надпись на предмете, 1 - рисованный звук. line - толщина контура, px."""
    H, W = shape; rg = np.random.default_rng(seed); top, bot = np.float64(top), np.float64(bot); P = np.vstack([top, bot]); m = 14+int(.35*np.hypot(*(along(top, .5)-along(bot, .5)))); x0, y0 = np.floor(P.min(0)-m).astype(int); x1, y1 = np.ceil(P.max(0)+m).astype(int); x0, y0 = max(x0, -W), max(y0, -H); x1, y1 = min(x1, 2*W), min(y1, 2*H); w, h = x1-x0, y1-y0
    tall = float(np.mean([np.hypot(*(along(top, t)-along(bot, t))) for t in (.1, .5, .9)])); long = float(np.mean([np.hypot(*np.diff(q, axis=0).T).sum() for q in (top, bot)])); line = (np.clip(.03*tall, 1.1, 3.2) if line is None else line); lay = np.zeros((h*S, w*S, 2), np.float32)
    for fat in (0., None):                                                        # буквы сжимаются в узкое место: стойки утолщаются, чтобы не стали нитками
        fat = 0. if fat == 0. else round(float(np.clip(.13/k-.15, 0, .16)), 2)*min(1., rough); G = [(c, *(glyph(c, font, cut, fat) if c.strip() else ([], .35))) for c in _signs(word)]; J_ = _gaps([g[0] for g in G], gap); adv = sum(g[2] for g in G)+sum(J_); k = long/(tall*adv)
    squeeze = k; pad = 0.
    if k > stretch: pad = (1-stretch/k)/2; k = stretch                            # слово короче места: буквы не растягиваются в кашу, а встают в середину
    unit = k*tall/long; x = 0.
    for (c, O, gw), gp in zip(G, J_):
        x += gp
        dv, sv, sk = rg.uniform(-.06, .06)*rough, 1+rg.uniform(-.08, .12)*rough, rg.uniform(-.1, .1)*rough; f = np.zeros(lay.shape[:2], np.uint8); o = f.copy(); I = []; J = []
        tp, bt = (min(p[:, 1].min() for p in O), max(p[:, 1].max() for p in O)) if O else (0, 1); a, b = (tp, bt) if tp < -.08 or bt > 1.08 else (0., 1.); a, b = min(a, 0.), max(b, 1.)      # Й, Ё, Ц, Щ: знак ужимается целиком, а не вылезает
        for p in O:
            q = p.copy(); q[:, 1] = (q[:, 1]-a)/(b-a)*(1+min(.1, .3*(b-a-1)))-min(.05, .3*-a); q = q+rg.normal(0, .022*rough, q.shape); q = dense(q, .09); q = q+rg.normal(0, .003*rough, q.shape)
            v = (q[:, 1]-.5)*sv+.5+dv; u = pad+(x+q[:, 0]+sk*(q[:, 1]-.5))*unit; Q = along(top, u)*(1-v[:, None])+along(bot, u)*v[:, None]-[x0, y0]; I.append(np.int32(np.round(Q*S))); J.append(np.int32(np.round((Q+rg.uniform(-.8, .8, 2)*line+rg.normal(0, .25, Q.shape))*S)))
        if I:
            cv2.fillPoly(f, I, 255, cv2.LINE_AA)
            if line > 0: cv2.polylines(o, I, True, 255, max(1, round(line*S)), cv2.LINE_AA)
            if line > 0 and rough > .3: cv2.polylines(o, J, True, 255, max(1, round(.45*line*S)), cv2.LINE_AA)
        f, o = f.astype(np.float32)/255, o.astype(np.float32)/255; al = np.maximum(f, o); lay[..., 1] = lay[..., 1]*(1-al)+o; lay[..., 0] = 1-(1-lay[..., 0])*(1-al); x += gw
    d = cv2.resize(lay, (w, h), interpolation=cv2.INTER_AREA); A, K = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32); X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1); q = np.s_[Y0-y0:Y1-y0, X0-x0:X1-x0]
    if X1 > X0 and Y1 > Y0: A[Y0:Y1, X0:X1] = d[q][..., 0]; K[Y0:Y1, X0:X1] = np.minimum(d[q][..., 1], d[q][..., 0])
    return A, K, squeeze

def rows(top, bot, n, gap=.12):
    """Место надписи -> n строк сверху вниз."""
    t = np.linspace(0, 1, 9); a, b = along(top, t), along(bot, t); h = (1-gap*(n-1))/n; return [(a+(b-a)*(i*(h+gap)), a+(b-a)*(i*(h+gap)+h)) for i in range(n)]
