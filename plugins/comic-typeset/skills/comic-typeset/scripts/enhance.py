"""waifu2x (модель cunet) на процессоре: убрать шум и артефакты сжатия."""
import os, sys, hashlib, tempfile, subprocess
import numpy as np
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'assets', 'waifu2x')

def _ncnn():
    try: import ncnn
    except ImportError:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--break-system-packages', 'ncnn'], check=True, capture_output=True); import ncnn
    return ncnn

def _model(noise):
    n = f'noise{noise}_model'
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

def enhance(a, noise=3, tile=384, lap=32):
    """a - RGB uint8. -> картинка того же размера"""
    H, W = a.shape[:2]; key = os.path.join(tempfile.gettempdir(), 'w2x_'+hashlib.md5(a.tobytes()+f'{a.shape}{noise}v3'.encode()).hexdigest()+'.npy')
    if os.path.exists(key): return np.load(key)                                     # повторный запуск страницы - мгновенно
    # вход ниже клонируется: Mat не держит память numpy, без clone() в картинку попадает мусор
    ncnn = _ncnn(); net = ncnn.Net(); net.opt.num_threads = os.cpu_count() or 2; m = _model(noise); net.load_param(m+'.param'); net.load_model(m+'.bin')
    p, al = 28, 4; acc = np.zeros((H, W, 3), np.float32); wt = np.zeros((H, W, 1), np.float32); st = tile-lap
    src = np.pad(a, ((p, p+al), (p, p+al), (0, 0)), 'reflect' if min(H, W) > p+al else 'edge')
    ramp = lambda n, lo, hi: np.minimum(np.minimum((np.arange(n)+1)/lap if lo else np.ones(n), ((n-np.arange(n))/lap) if hi else np.ones(n)), 1)
    for y in range(0, max(1, H-lap), st):
        for x in range(0, max(1, W-lap), st):
            h, w = min(tile, H-y), min(tile, W-x); hh, ww = (h+al-1)//al*al, (w+al-1)//al*al; b = src[y:y+hh+2*p, x:x+ww+2*p]
            ex = net.create_extractor(); inp = np.ascontiguousarray(b.transpose(2, 0, 1)/255., np.float32); ex.input('Input1', ncnn.Mat(inp).clone()); _, o = ex.extract('Eltwise4'); o = np.array(o).transpose(1, 2, 0)[:h, :w]
            k = np.outer(ramp(h, y > 0, y+h < H), ramp(w, x > 0, x+w < W))[..., None].astype(np.float32); s = np.s_[y:y+h, x:x+w]; acc[s] += o*k; wt[s] += k
    out = (np.clip(acc/wt, 0, 1)*255+.5).astype(np.uint8); np.save(key, out); return out
