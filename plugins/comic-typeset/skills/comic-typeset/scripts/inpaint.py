"""Дорисовка рисунка под стёртым звуком нейросетью LaMa (big-lama, Apache-2.0). Ставится сама при первом сложном фоне: около 1-3 минут."""
import math, os, subprocess, sys, tempfile
import numpy as np, cv2
URL = 'https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt'
_net = None
def net():
    global _net
    if _net is None:
        try:
            import torch; torch.jit.load
        except (ImportError, AttributeError):                                     # в новых версиях torch нет jit.load
            if 'torch' in sys.modules: raise RuntimeError('стоит слишком новый torch: pip install torch==2.8.0 --break-system-packages и повторить')
            print('ставлю нейросеть для фона, это 1-3 минуты...', flush=True); subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--break-system-packages', 'torch==2.8.0'], check=True, capture_output=True, timeout=900); import torch
        p = os.path.join(tempfile.gettempdir(), 'big-lama.pt')
        if not os.path.exists(p) or os.path.getsize(p) < 2e8: subprocess.run(['curl', '-fsSL', '-o', p, URL], check=True, timeout=280)
        _net = torch.jit.load(p, map_location='cpu').eval()
    return _net

def plain(a, g, tol=8):
    """Пятно, вокруг которого фон везде ровный: нейросеть рисует на нём крупинки, а нужен просто цвет. -> (цвет, где заливать)"""
    b = a.copy(); ok = np.zeros(g.shape, bool); near = cv2.dilate(g.astype(np.uint8), np.ones((5, 5), np.uint8)); n, l = cv2.connectedComponents(cv2.dilate(near, np.ones((9, 9), np.uint8)))
    for i in range(1, n):
        c = l == i; ring = (cv2.dilate(c.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & (near == 0); v = a[ring]
        if len(v) > 40 and np.ptp(np.percentile(v, (.5, 99.5), axis=0), axis=0).max() <= tol: q = c & g; b[q] = np.median(v, axis=0); ok |= q
    return b, ok

def field(src, out, m, k=10, tol=8):
    """Поле страницы и промежуток между кадрами: если строка или столбец стёртого с обоих концов упирается в одно и то же ровное поле, там тоже поле. Меняет out."""
    H, W = m.shape; near = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0; n = 0; S = np.ascontiguousarray(src)
    B = np.concatenate([S[0], S[-1], S[:, 0], S[:, -1]]); c = np.median(B, 0); ok = (np.abs(S.astype(int)-c).max(2) <= tol) & ~near
    if (np.abs(B-c).max(1) <= tol).mean() < .5: return 0
    _, l = cv2.connectedComponents(ok.astype(np.uint8), connectivity=4); e = np.unique(np.concatenate([l[0], l[-1], l[:, 0], l[:, -1]])); F = np.isin(l, e[e > 0])
    for turn in (False, True):
        f, g, o = (F.T, near.T, out.transpose(1, 0, 2)) if turn else (F, near, out)
        for y in np.where(g.any(1))[0]:
            r = np.flatnonzero(np.diff(np.r_[0, g[y].astype(np.int8), 0]))
            for a, b in r.reshape(-1, 2):
                if a >= k and b+k <= g.shape[1] and f[y, a-k:a].all() and f[y, b:b+k].all(): o[y, a:b] = c; n += 1
    return n

def _lines(im, m, pad):
    """Прямые, которые уходят под стёртое и выходят с другой стороны (рамка кадра, край поля): [(точка, направление, длина)] по известным участкам."""
    y, x = np.where(m); y0, x0 = max(0, y.min()-pad), max(0, x.min()-pad); q = np.s_[y0:y.max()+pad+1, x0:x.max()+pad+1]; g = cv2.cvtColor(im[q], cv2.COLOR_RGB2GRAY); off = cv2.dilate(m[q].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    L = cv2.createLineSegmentDetector().detect(g)[0]; S = []
    for a, b, c, d in (L.reshape(-1, 4) if L is not None else ()):
        n = math.hypot(c-a, d-b); t = np.linspace(0, 1, max(2, int(n))); hid = off[np.clip((b+(d-b)*t).round().astype(int), 0, off.shape[0]-1), np.clip((a+(c-a)*t).round().astype(int), 0, off.shape[1]-1)]
        if n >= 45 and hid.mean() < .1: S.append((n, np.array([a+x0, b+y0]), np.array([c+x0, d+y0])))
    return sorted(S, key=lambda s: -s[0])

def straight(src, out, m, pad=320, half=70, base=40):
    """Рамка кадра и белое поле под звуком: сеть их размазывает, а они прямые - продолжить с обеих сторон. Меняет out, -> сколько отрезков продолжено."""
    H, W = m.shape; hid = cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0; S = _lines(src, m, pad); done = []; n = 0; put = np.zeros(m.shape, np.float32)
    if len(S) < 2: return 0
    N = np.array([z[0] for z in S[:400]]); E = np.array([[z[1], z[2]] for z in S[:400]]); U_ = (E[:, 1]-E[:, 0])/N[:, None]; I_, J_ = np.where(np.triu(np.abs(U_[:, None, 0]*U_[None, :, 1]-U_[:, None, 1]*U_[None, :, 0]) < .05, 1)); C0 = E.mean(1); V = C0[J_]-C0[I_]; D = np.hypot(*V.T)+1e-6; V /= D[:, None]
    near = [np.abs(((E[K_]-C0[I_][:, None])*np.c_[-V[:, 1], V[:, 0]][:, None]).sum(2)).max(1) for K_ in (I_, J_)]; good = (np.maximum(*near) < 5) & (D > .5*(N[I_]+N[J_])+8); order = np.where(good)[0]; order = order[np.argsort(-(N[I_]+N[J_])[order])][:400]
    for o_ in order:                                                         # пары отрезков на одной прямой, длинные - первыми
            la, lb = N[I_[o_]], N[J_[o_]]; P = np.vstack([E[I_[o_]], E[J_[o_]]]); w = np.linalg.svd(P-P.mean(0))[2][0]; p = P.mean(0); s = (P-p)@w; ss = np.sort(s); lo, hi = ss[1], ss[2]; k = np.array([-w[1], w[0]])
            if np.abs((P-p)@k).max() > 2.5 or not 8 < hi-lo < 9*(la+lb) or {0, 1} not in ({*np.argsort(s)[:2]}, {*np.argsort(s)[2:]}): continue
            mid = p+w*(lo+hi)/2
            if any(abs((mid-p2)@k2) < 2.5 and abs(w@w2) > .999 and lo2-5 < (mid-p2)@w2 < hi2+5 for p2, w2, k2, lo2, hi2 in done): continue
            T, R = np.meshgrid(np.arange(math.floor(lo-base-20), math.ceil(hi+base+20)+1), np.arange(-half, half+1), indexing='ij'); X, Y = (p[0]+T*w[0]+R*k[0]).astype(np.float32), (p[1]+T*w[1]+R*k[1]).astype(np.float32)
            I = cv2.remap(src, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32); G = (cv2.remap(hid.astype(np.float32), X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1) < .01); t = T[:, 0]; Z = []
            for r in range(2*half+1):                                         # для каждой параллели: ровный ли цвет с обеих сторон и один ли он
                g = G[:, r]; A = I[(t <= (lo+hi)/2) & g, r][-base:]; B = I[(t > (lo+hi)/2) & g, r][:base]
                far_ = [np.percentile(np.abs(z-np.median(z, 0)).max(1), 85) if len(z) >= 15 else 255 for z in (A, B)]; a_, b_ = (np.median(z, 0) if len(z) else np.full(3, 128.) for z in (A, B)); d_ = np.abs(a_-b_).max(); Z.append((a_, b_, max(far_) < (8 if abs(r-half) <= 12 else 4) and d_ < 12, max(far_) < 40 and d_ < 40))      # вдали от кромки продолжается только чистое поле, фактурный рисунок закроет сеть
            fit = np.array([z[3] for z in Z]).astype(np.uint8); fit = cv2.morphologyEx(np.pad(fit, 6)[None], cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8))[0][6:-6] > 0      # сама кромка дрожит на 1-2 точки: это не разрыв
            if not fit[half]: continue
            calm = np.where([z[2] for z in Z])[0]; fit &= np.array([len(calm) > 0 and np.abs(calm-v).min() <= 4 for v in range(len(fit))])      # дальше от кромки начинается рисунок
            if not fit[half]: continue
            r0 = r1 = half
            while r0 > 0 and fit[r0-1]: r0 -= 1
            while r1 < 2*half and fit[r1+1]: r1 += 1
            C = np.array([(z[0]+z[1])/2 for z in Z[r0:r1+1]]); even = np.array([z[2] for z in Z[r0:r1+1]])
            run = np.split(np.arange(len(C)), np.where(~(even[1:] & even[:-1] & (np.abs(np.diff(C, axis=0)).max(1) < 12)))[0]+1)
            if max(len(v) for v in run) < 10: continue                                       # рядом нет ровного поля: это штриховка, а не рамка
            if r1-r0 < 4 or np.ptp(C.mean(1)) < 90: continue                  # нет самой границы: одноцветное место сеть закроет сама
            q = np.s_[max(r0, half-4)-r0:min(r1, half+4)-r0+1]; mid = (t > lo) & (t < hi); see = G[mid][:, r0:r1+1][:, q]
            if see.sum() > 20 and (np.abs(I[mid][:, r0:r1+1][:, q]-C[None, q]).max(2)[see] < 60).mean() < .75: continue      # между отрезками виден рисунок: линия и правда прерывается
            y, x = np.where(m & (put == 0)); s = np.c_[x, y]-p; al, ac = s@w, s@k+half; ok = (al > lo-base) & (al < hi+base) & (ac >= r0) & (ac <= r1); y, x, al, ac = y[ok], x[ok], al[ok], ac[ok]
            if not len(y): continue
            j = np.clip(np.floor(ac).astype(int)-r0, 0, len(C)-2); fr = (ac-r0-j)[:, None]; val = C[j]*(1-fr)+C[j+1]*fr; e = np.clip(np.minimum(ac-r0 if r0 else np.full(len(ac), 9.), r1-ac if r1 < 2*half else np.full(len(ac), 9.))/1.2, 0, 1)[:, None]; out[y, x] = (out[y, x]*(1-e)+val*e).round().clip(0, 255).astype(np.uint8); put[y, x] = 1; done.append((p, w, k, lo, hi)); n += 1
    return n

def fill(im, m, pad=160):
    """im - RGB uint8, m - маска. Считается только участок вокруг маски."""
    import hashlib; key = os.path.join(tempfile.gettempdir(), 'lama_'+hashlib.md5(np.ascontiguousarray(im).tobytes()+np.packbits(m).tobytes()+f'{im.shape}{pad}v1'.encode()).hexdigest()+'.npy')
    if os.path.exists(key): return np.load(key)                                   # повторный запуск с теми же рамками - мгновенно
    f = net(); import torch; ys, xs = np.where(m); y0, x0, y1, x1 = max(0, ys.min()-pad), max(0, xs.min()-pad), min(im.shape[0], ys.max()+pad), min(im.shape[1], xs.max()+pad); a, k = im[y0:y1, x0:x1], m[y0:y1, x0:x1].astype(np.uint8); s = min(1., 1400/max(a.shape[:2])); h, w = a.shape[:2]
    if s < 1: a, k = cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.resize(k, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
    H, W = -a.shape[0] % 8, -a.shape[1] % 8; A, K = [cv2.copyMakeBorder(z, 0, H, 0, W, cv2.BORDER_REFLECT) for z in (a, k)]
    with torch.no_grad(): o = f(torch.from_numpy(A.copy()).permute(2, 0, 1)[None].float()/255, torch.from_numpy(K)[None, None].float())
    o = (o[0].permute(1, 2, 0).numpy().clip(0, 1)*255).round().astype(np.uint8)[:a.shape[0], :a.shape[1]]; o = cv2.resize(o, (w, h), interpolation=cv2.INTER_CUBIC) if s < 1 else o; r = im.copy(); q = r[y0:y1, x0:x1]; g = m[y0:y1, x0:x1]; b, even = plain(im[y0:y1, x0:x1], g); q[g] = np.where(even[..., None], b, o)[g]; straight(im, r, m); field(im, r, m); np.save(key, r); return r
