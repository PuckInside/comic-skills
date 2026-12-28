"""waifu2x (модель cunet) на процессоре: убрать шум и артефакты сжатия, по просьбе увеличить вдвое."""
import os, sys, hashlib, tempfile, subprocess
import numpy as np
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'assets', 'waifu2x')
NOISE = 3                                               # наибольшая чистка, другой в скилле нет

def _ncnn():
    try: import ncnn
    except ImportError:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--break-system-packages', 'ncnn'], check=True, capture_output=True); import ncnn
    return ncnn

def _run(a, name, s, p, al, tile=384, lap=32):
    """a - RGB uint8 -> картинка в s раз больше. p - поля, которые съедает модель, al - кратность стороны куска."""
    H, W = a.shape[:2]; key = os.path.join(tempfile.gettempdir(), 'w2x_'+hashlib.md5(a.tobytes()+f'{a.shape}{name}v4'.encode()).hexdigest()+'.npy')
    if os.path.exists(key): return np.load(key)                                     # повторный запуск страницы - мгновенно
    # вход ниже клонируется: Mat не держит память numpy, без clone() в картинку попадает мусор
    ncnn = _ncnn(); net = ncnn.Net(); net.opt.num_threads = os.cpu_count() or 2; m = f'{HERE}/{name}'; net.load_param(m+'.param'); net.load_model(m+'.bin')
    acc = np.zeros((H*s, W*s, 3), np.float32); wt = np.zeros((H*s, W*s, 1), np.float32); st = tile-lap
    src = np.pad(a, ((p, p+al), (p, p+al), (0, 0)), 'reflect' if min(H, W) > p+al else 'edge')
    ramp = lambda n, lo, hi: np.minimum(np.minimum((np.arange(n)+1)/(lap*s) if lo else np.ones(n), ((n-np.arange(n))/(lap*s)) if hi else np.ones(n)), 1)
    for y in range(0, max(1, H-lap), st):
        for x in range(0, max(1, W-lap), st):
            h, w = min(tile, H-y), min(tile, W-x); hh, ww = (h+al-1)//al*al, (w+al-1)//al*al; b = src[y:y+hh+2*p, x:x+ww+2*p]
            ex = net.create_extractor(); inp = np.ascontiguousarray(b.transpose(2, 0, 1)/255., np.float32); ex.input('Input1', ncnn.Mat(inp).clone()); _, o = ex.extract('Eltwise4'); o = np.array(o).transpose(1, 2, 0)[:h*s, :w*s]
            k = np.outer(ramp(h*s, y > 0, y+h < H), ramp(w*s, x > 0, x+w < W))[..., None].astype(np.float32); q = np.s_[y*s:(y+h)*s, x*s:(x+w)*s]; acc[q] += o*k; wt[q] += k
    out = (np.clip(acc/wt, 0, 1)*255+.5).astype(np.uint8); np.save(key, out); return out

def denoise(a): return _run(a, f'noise{NOISE}_model', 1, 28, 4)

def upscale(a, scale=1):
    """Готовая, уже очищенная страница -> вдвое больше. 1 - как есть."""
    return a if scale == 1 else _run(a, 'scale2.0x_model', 2, 18, 2)

def check(scale):
    if scale not in (1, 2): raise ValueError(f'scale={scale}: можно только 1 или 2')

def load(path):
    """Страница с диска -> очищенная, данные файла, как была."""
    import core as T
    a, meta = T.load(path); return denoise(a), meta, a

def note(shape, scale): return f'waifu2x: шум {NOISE}'+(f', увеличено x{scale}: {shape[1]*scale}x{shape[0]*scale}' if scale > 1 else '')
