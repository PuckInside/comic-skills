"""Центр бабла на рисованных примерах с известным ответом: python tests/test_center.py
Английский текст в них нарочно сдвинут от середины: русский должен встать по баблу, а не по старому тексту.
Срезанный или закрытый бабл - середина целого овала; слитый с белым полем ('в поле') - середина видимой части."""
import os, sys
import numpy as np, cv2
sys.dont_write_bytecode = True
sys.path.insert(0, os.environ.get('SCRIPTS') or os.path.join(os.path.dirname(os.path.abspath(__file__)), '../plugins/comic-typeset/skills/comic-typeset/scripts'))
import balloon as U

KINDS = ['целый', 'верх', 'низ', 'лево', 'право', 'угол', 'сосед сверху', 'сосед снизу', 'сосед сбоку', 'сосед и панель', 'в поле']

def oval(c, a, b, p, rng, n=240):
    t = np.linspace(0, 2*np.pi, n, endpoint=False); w = 1+sum(rng.normal(0, .007)*np.cos(k*t+rng.uniform(0, 6)) for k in (2, 3, 4)); C, S = np.cos(t), np.sin(t)
    return np.c_[c[0]+a*w*np.sign(C)*np.abs(C)**(2/p), c[1]+b*w*np.sign(S)*np.abs(S)**(2/p)]

def scene(kind, seed, size=1.):
    """-> картинка, точка в бабле, центр целого бабла, полуоси."""
    rng = np.random.default_rng(seed*100+KINDS.index(kind)); W, H = int(1000*size), int(650*size); px0, py0, px1, py1 = [int(v*size) for v in (30, 30, 970, 620)]
    im = np.full((H, W, 3), 255 if kind == 'в поле' else rng.choice([255, 8]), np.uint8); im[py0:py1, px0:px1] = rng.integers(90, 190, 3)
    for _ in range(14): q = rng.integers([px0, py0], [px1, py1], (2, 2)); cv2.line(im, tuple(map(int, q[0])), tuple(map(int, q[1])), tuple(map(int, rng.integers(20, 200, 3))), int(3*size))
    a, b = rng.uniform(110, 210)*size, rng.uniform(75, 130)*size; c = np.array([rng.uniform(300, 700), rng.uniform(260, 390)])*size; h = rng.uniform(.15, .6)      # h - какая доля полуоси спрятана
    if kind in ('верх', 'угол', 'в поле'): c[1] = py0+b*(1-h)
    if kind == 'низ': c[1] = py1-b*(1-h)
    if kind in ('лево', 'угол'): c[0] = px0+a*(1-h)
    if kind in ('право', 'сосед и панель'): c[0] = px1-a*(1-h)
    p = rng.uniform(2, 2.5); art = im.copy(); vis = np.zeros((H, W), np.uint8); poly = lambda q: [np.round(q*16).astype(np.int32)]
    def put(q): cv2.fillPoly(art, poly(q), (255,)*3, cv2.LINE_AA, 4); cv2.polylines(art, poly(q), True, (10,)*3, max(1, round(2.5*size)), cv2.LINE_AA, 4)
    O = oval(c, a, b, p, rng); s = rng.choice([-1, 1]); r = np.array([a*.45*s, b*.9]); put(O); tail = np.array([c+r+[-9*size, -4], c+r+[9*size, -4], c+r*[1.3, 1.45]]); cv2.fillPoly(art, poly(tail), (255,)*3, cv2.LINE_AA, 4); cv2.polylines(art, poly(tail[[0, 2, 1]]), False, (10,)*3, max(1, round(2.5*size)), cv2.LINE_AA, 4)
    if kind.startswith('сосед'):
        a2, b2 = a*rng.uniform(.8, 1.5), b*rng.uniform(.7, 1.1); d = {'сосед снизу': (rng.uniform(-.3, .3)*a, b*(1-h)+b2), 'сосед сбоку': (-(a*(1-h)+a2), rng.uniform(-.3, .3)*b)}.get(kind, (rng.uniform(-.3, .3)*a, -(b*(1-h)+b2))); put(oval(c+d, a2, b2, p, rng))
    out = im.copy(); out[py0:py1, px0:px1] = art[py0:py1, px0:px1]
    if kind == 'в поле': cv2.fillPoly(vis, poly(O), 255, cv2.LINE_AA, 4); e = vis > 127; e[py0:] = False; out[e] = 255; bar = np.abs(np.arange(W)-c[0]) > a*.93; out[py0-2:py0+1, bar & (np.arange(W) > px0) & (np.arange(W) < px1)] = 10
    else: cv2.rectangle(out, (px0, py0), (px1, py1), (8,)*3, max(2, round(3*size)))
    # английский текст: внутри видимой части, но не по центру
    cap = 15*size; free = np.zeros((H, W), np.uint8); cv2.fillPoly(free, poly(O), 1, cv2.LINE_8, 4); free[:py0+4] = free[py1-4:] = 0; free[:, :px0+4] = free[:, px1-4:] = 0
    if kind.startswith('сосед'): cv2.fillPoly(free, poly(oval(c+d, a2*1.03, b2*1.03, p, np.random.default_rng(0))), 0, cv2.LINE_8, 4)
    dt = cv2.distanceTransform(np.pad(free, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]; best = None
    for _ in range(300):
        at = c+rng.uniform(-.35, .35, 2)*[a, b]; n = int(rng.integers(2, 4)); w = rng.uniform(.75, 1.05)*a; q = [(at[0]+u*w/2, at[1]+v*(n*cap*1.6)/2) for u in (-1, 1) for v in (-1, 1)]
        if all(0 <= y < H and 0 <= x < W and dt[int(y), int(x)] > .5*cap for x, y in q): best = at, n, w; break
    if best is None: return None
    at, n, w = best
    for i in range(n):
        t = ''.join(rng.choice(list('ABCDEFGHKLMNOPRSTUVWXYZ '), 40)); k = cap/21; cnt = max(3, int(w*rng.uniform(.8, 1)/(k*20))); t = t[:cnt]; (tw, _), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, k, 1); cv2.putText(out, t, (int(at[0]-tw/2), int(at[1]+(i-(n-1)/2)*cap*1.6+cap/2)), cv2.FONT_HERSHEY_SIMPLEX, k, (12,)*3, max(1, round(1.6*size)), cv2.LINE_AA)
    if kind == 'в поле': v = np.zeros((H, W), np.uint8); cv2.fillPoly(v, poly(O), 1, cv2.LINE_8, 4); y, x = np.where(v[py0:]); c = np.array([x.mean(), y.mean()+py0])      # за линией панели только белое поле: читатель видит бабл до неё
    return out, tuple(map(float, at)), c, (a, b)

def measure(kind, n=24, sizes=(1., 1.8)):
    """Промах центра по каждой оси, в долях высоты и ширины бабла; второе - промах, если поставить как английский текст."""
    e, base = [], []
    for s in range(n):
        q = scene(kind, s, sizes[s % len(sizes)])
        if q is None: continue
        im, at, c, ab = q
        try: B = U.find(im, at); z = np.abs((np.array(B.center)-c)/ab/2).max()
        except Exception as x: z = 1.
        e.append(z); base.append(np.abs((np.array(at)-c)/ab/2).max())
    return np.array(e), np.array(base)

if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    bad = 0
    with ProcessPoolExecutor(min(4, os.cpu_count())) as ex:
        for k, (e, b) in zip(KINDS, ex.map(measure, KINDS)):
            lim = .10 if k == 'в поле' else .06; ok = np.percentile(e, 85) < lim; bad += not ok
            print(f"{'ok ' if ok else 'НЕТ'} {k:15s} промах: средний {e.mean():.1%}, у 85% баблов меньше {np.percentile(e, 85):.1%}, худший {e.max():.1%}   (английский текст: {b.mean():.1%})", flush=True)
    sys.exit(bool(bad))
