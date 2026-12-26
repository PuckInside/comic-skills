"""waifu2x (модель cunet) на процессоре: убрать шум и артефакты сжатия, при нужде увеличить вдвое.
    python enhance.py page.jpg [out.png] [noise=3] [scale=1|2]"""
import os, sys, hashlib, tempfile, subprocess
import numpy as np
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'assets', 'waifu2x')
SMALL = (700, 900)                                      # увеличивать, только если страница меньше и по ширине, и по высоте

def _ncnn():
    try: import ncnn
    except ImportError:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--break-system-packages', 'ncnn'], check=True, capture_output=True); import ncnn
    return ncnn

def _model(noise, scale):
    n = f"noise{noise}_{'scale2.0x_' if scale == 2 else ''}model"
    if os.path.exists(f'{HERE}/{n}.bin'): return f'{HERE}/{n}'
    d = os.path.join(tempfile.gettempdir(), 'waifu2x')                                      # остальные уровни шума докачиваются с PyPI
    if not os.path.exists(f'{d}/{n}.bin'):
        import json, urllib.request as u, tarfile, io
        os.makedirs(d, exist_ok=True); g = lambda x: u.urlopen(x, timeout=120).read()
        try:
            url = next(f['url'] for f in json.loads(g('https://pypi.org/pypi/waifu2x-ncnn-vulkan-python/1.0.4/json'))['urls'] if f['filename'].endswith('.tar.gz'))
            with tarfile.open(fileobj=io.BytesIO(g(url))) as t:
                for f in t:
                    if '/models-cunet/' in f.name and f.isfile(): open(os.path.join(d, os.path.basename(f.name)), 'wb').write(t.extractfile(f).read())
        except Exception as e: print('докачка не удалась:', e)
    if not os.path.exists(f'{d}/{n}.bin'): raise RuntimeError(f'модель шума {noise} не скачалась, встроен уровень 3')
    return f'{d}/{n}'

def pick_scale(w, h): return 2 if w < SMALL[0] and h < SMALL[1] else 1

def enhance(a, noise=3, scale=None, tile=384, lap=32):
    """a - RGB uint8. -> (картинка, масштаб)"""
    H, W = a.shape[:2]; scale = scale or pick_scale(W, H); key = os.path.join(tempfile.gettempdir(), 'w2x_'+hashlib.md5(a.tobytes()+f'{a.shape}{noise}{scale}v2'.encode()).hexdigest()+'.npy')
    if os.path.exists(key): return np.load(key), scale                                     # повторный запуск страницы - мгновенно
    # вход ниже клонируется: Mat не держит память numpy, без clone() в картинку попадает мусор
    ncnn = _ncnn(); net = ncnn.Net(); net.opt.num_threads = os.cpu_count() or 2; m = _model(noise, scale); net.load_param(m+'.param'); net.load_model(m+'.bin')
    p, al = (18, 2) if scale == 2 else (28, 4); acc = np.zeros((H*scale, W*scale, 3), np.float32); wt = np.zeros((H*scale, W*scale, 1), np.float32); st = tile-lap; q = p+al+tile
    src = np.pad(a, ((p, p+al), (p, p+al), (0, 0)), 'reflect' if min(H, W) > p+al else 'edge')
    ramp = lambda n, lo, hi: np.minimum(np.minimum((np.arange(n)+1)/(lap*scale) if lo else np.ones(n), ((n-np.arange(n))/(lap*scale)) if hi else np.ones(n)), 1)
    for y in range(0, max(1, H-lap), st):
        for x in range(0, max(1, W-lap), st):
            h, w = min(tile, H-y), min(tile, W-x); hh, ww = (h+al-1)//al*al, (w+al-1)//al*al; b = src[y:y+hh+2*p, x:x+ww+2*p]
            ex = net.create_extractor(); inp = np.ascontiguousarray(b.transpose(2, 0, 1)/255., np.float32); ex.input('Input1', ncnn.Mat(inp).clone()); _, o = ex.extract('Eltwise4'); o = np.array(o).transpose(1, 2, 0)[:h*scale, :w*scale]
            k = np.outer(ramp(h*scale, y > 0, y+h < H), ramp(w*scale, x > 0, x+w < W))[..., None].astype(np.float32); s = np.s_[y*scale:(y+h)*scale, x*scale:(x+w)*scale]; acc[s] += o*k; wt[s] += k
    out = (np.clip(acc/wt, 0, 1)*255+.5).astype(np.uint8); np.save(key, out); return out, scale

def tone_loss(a, b, scale=1):
    """Насколько стёрлась мелкая регулярная фактура (растр): доля потерянной мелкой ряби там, где она была сплошной."""
    import cv2
    g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32); r = cv2.cvtColor(b if scale == 1 else cv2.resize(b, a.shape[1::-1], interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY).astype(np.float32)
    f = lambda z: cv2.blur(np.abs(z-cv2.GaussianBlur(z, (0, 0), 3)), (25, 25)); A, B = f(g), f(r); m = A > 14; e = cv2.erode(m.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    return (float(e.mean()), float(1-(B[e]/A[e]).mean()) if e.mean() > .01 else 0.)

if __name__ == '__main__':
    import typeset as T
    kv = dict(x.split('=') for x in sys.argv[1:] if '=' in x); f = [x for x in sys.argv[1:] if '=' not in x]; a, meta = T.load(f[0]); b, s = enhance(a, int(kv.get('noise', 3)), int(kv['scale']) if 'scale' in kv else None); o = f[1] if len(f) > 1 else os.path.splitext(os.path.basename(f[0]))[0]+'_hq.png'; T.save(b, o, meta); print(f'{o}: шум {kv.get("noise", 3)}, масштаб x{s}, {b.shape[1]}x{b.shape[0]}')
