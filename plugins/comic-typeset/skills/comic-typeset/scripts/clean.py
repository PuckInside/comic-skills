"""Стирание надписей на рисунке: весь цвет надписей разом, рисунок и баблы под защитой, ровное - цветом, остальное - нейросетью."""
import numpy as np, cv2
import balloon as U, inpaint as N

NAMED = dict(white=(255, 255, 255), black=(12, 12, 12), red=(215, 30, 30), yellow=(250, 210, 30))
def colour(im, c):
    """'white', '#rrggbb', (r,g,b) или '@x,y' - взять с оригинала в этой точке."""
    if isinstance(c, str) and c[0] == '@': x, y = map(int, c[1:].split(',')); return tuple(int(v) for v in np.median(im[max(0, y-1):y+2, max(0, x-1):x+2].reshape(-1, 3), 0))
    if isinstance(c, str) and c[0] == '#': return tuple(int(c[i:i+2], 16) for i in (1, 3, 5))
    return NAMED[c] if isinstance(c, str) else tuple(int(v) for v in c)

def poly(shape, areas):
    """Боксы (x0,y0,x1,y1) и многоугольники [(x,y)...] -> маска."""
    m = np.zeros(shape, np.uint8)
    for a in areas:
        a = [(a[0], a[1]), (a[2], a[1]), (a[2], a[3]), (a[0], a[3])] if np.ndim(a[0]) == 0 else a; cv2.fillPoly(m, [np.int32(np.round(a))], 1)
    return m > 0

def like(im, c, tol):
    """Пиксели этого цвета. У цветных букв свет и тень прощаются, у чёрных и белых - нет."""
    lab = cv2.cvtColor(im.astype(np.float32)/255, cv2.COLOR_RGB2LAB); v = cv2.cvtColor(np.float32([[c]])/255, cv2.COLOR_RGB2LAB)[0, 0]; d = lab-v; sat = np.hypot(v[1], v[2]); k = .6 if sat > 45 else 1.; tol = min(tol, 15) if sat < 8 and v[0] > 90 else tol      # белые буквы на светлом фоне: строже
    return np.sqrt((k*d[..., 0])**2+d[..., 1]**2+d[..., 2]**2) < tol

def mask(im, items, guard, tol=30):
    """items: [(место буквы (маска), цвета букв, ширина обводки, цвета обводки)]; guard - рисунок и баблы. Место каждой надписи берётся с запасом, цвет ищется во всех сразу."""
    m = np.zeros(im.shape[:2], bool); zone = np.zeros_like(m); cols = []
    dark = []
    for z, cs, w, ol in items:
        zone |= z; dark += [tuple(c) for c in ol if tuple(c) not in dark]
        for c in cs: cols.append((tuple(c), w)) if (tuple(c), w) not in cols else None
    for c, w in cols:
        a = like(im, c, tol) & ~guard; n, l, s, _ = cv2.connectedComponentsWithStats(a.astype(np.uint8), connectivity=8); own = np.bincount(l[zone], minlength=n) >= .55*s[:, 4]; own[0] = False; k = ((a & zone) | own[l]).astype(np.uint8); n, l, s, _ = cv2.connectedComponentsWithStats(k, connectivity=8); k = np.isin(l, 1+np.flatnonzero(s[1:, 4] >= 12)); g = int(np.ceil(w))+3; m |= cv2.dilate((k & ~guard).astype(np.uint8), U.EL(g)) > 0
    if dark:                                                                      # обрывки контура рядом с буквами. Рисунок вокруг и сам тёмный - не трогаем: это штриховка, а не обводка
        w = max(w for _, _, w, _ in items); d = cv2.dilate(m.astype(np.uint8), U.EL(6+int(2*w))) > 0; k = np.any([like(im, c, 1.2*tol) for c in dark], 0); away = ~(cv2.dilate(m.astype(np.uint8), U.EL(int(w)+4)) > 0) & ~guard; box = lambda a: cv2.boxFilter(a.astype(np.float32), -1, (91, 91), normalize=False)
        busy = box(k & away)/np.maximum(box(away), 1) > .06; near = d & ~m & ~busy & (box(away) > 200); n, l, s, _ = cv2.connectedComponentsWithStats((k & near).astype(np.uint8), connectivity=8); q = cv2.dilate(np.isin(l, 1+np.flatnonzero(s[1:, 4] >= 2)).astype(np.uint8), U.EL(4)) > 0; m |= q | (cv2.dilate(m.astype(np.uint8), U.EL(2)) > 0) & ~busy      # и мягкий край обводки
        mix = _mix([c for c, _ in cols], dark)                                     # кайма: смесь цвета букв и обводки, вплотную к стёртому
        if mix: q = np.any([like(im, c, 14) for c in mix], 0) & (cv2.dilate(m.astype(np.uint8), U.EL(5)) > 0) & ~m; m |= cv2.dilate(q.astype(np.uint8), U.EL(2)) > 0
    return m & ~guard

def _mix(cols, dark):
    """Промежуточные цвета на краю цветной буквы с обводкой. У чёрно-белых букв их не отличить от рисунка."""
    return [tuple(np.array(a)*t+np.array(b)*(1-t)) for a in cols if np.ptp(a) > 90 for b in dark for t in (.25, .45, .65, .85)]

def fill(im, m, paint=(), above=None):
    """paint: [(маска, цвет)] - участки, где заведомо ровный цвет; above - баблы поверх надписей: нейросеть их не видит, иначе вокруг останется светлая кайма. -> (картинка, чем закрыто)"""
    out = im.copy(); left = m.copy()
    if above is not None:
        n, l = cv2.connectedComponents(above.astype(np.uint8)); hit = np.setdiff1d(np.unique(l[(cv2.dilate(m.astype(np.uint8), U.EL(4)) > 0) & above]), [0]); left |= cv2.dilate(np.isin(l, hit).astype(np.uint8), U.EL(2)) > 0
    for z, c in paint: out[z] = c; left &= ~z
    if left.any():                                                                # поле страницы и промежутки между кадрами: цвет, а не нейросеть
        a = out.copy(); a[left] = (1, 254, 3); b = a.copy()
        if N.field(out, b, left): q = left & (b != a).any(2); out[q] = b[q]; left &= ~q
        b, even = N.plain(out, left); q = left & even; out[q] = b[q]; left &= ~q
    if not left.any(): return out, 'ровный цвет'
    try:
        n, l = cv2.connectedComponents(cv2.dilate(left.astype(np.uint8), np.ones((121, 121), np.uint8))); P = [left & (l == i) for i in range(1, n)]; box = lambda q: (lambda y, x: (np.ptp(y)+320)*(np.ptp(x)+320))(*np.where(q)); P = P if sum(map(box, P)) < .8*box(left) else [left]; r = out.copy(); how = 'нейросеть'      # далёкие друг от друга звуки считаются по отдельности: быстрее
        for q in P: r[q] = N.fill(out, q)[q]
    except Exception as e: r = cv2.inpaint(out, left.astype(np.uint8), 5, cv2.INPAINT_TELEA); how = f'ПРОСТАЯ ЗАЛИВКА, нейросеть не встала ({type(e).__name__}: {str(e)[:90]})'
    out[left] = r[left]; return out, how

def rest(before, after, m, cols, tol=26, dark=()):
    """Остатки цвета надписей внутри стёртого места, которых рядом в рисунке нет."""
    k = np.any([like(after, c, tol) for c in cols]+[like(after, c, 14) for c in _mix(cols, dark)], 0) & m; n, l, s, _ = cv2.connectedComponentsWithStats(k.astype(np.uint8), connectivity=8); k = np.isin(l, 1+np.flatnonzero(s[1:, 4] >= 10)); return (cv2.dilate(k.astype(np.uint8), U.EL(4)) > 0) & m
