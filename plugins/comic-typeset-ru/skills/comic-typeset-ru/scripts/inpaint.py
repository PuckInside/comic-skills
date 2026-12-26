"""Дорисовка рисунка под стёртым звуком нейросетью LaMa (big-lama, Apache-2.0). Ставится сама при первом сложном фоне: около 1-3 минут."""
import os, subprocess, sys, tempfile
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
            subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--break-system-packages', 'torch==2.8.0'], check=True, capture_output=True, timeout=500); import torch
        p = os.path.join(tempfile.gettempdir(), 'big-lama.pt')
        if not os.path.exists(p) or os.path.getsize(p) < 2e8: subprocess.run(['curl', '-fsSL', '-o', p, URL], check=True, timeout=280)
        _net = torch.jit.load(p, map_location='cpu').eval()
    return _net

def fill(im, m, pad=160):
    """im - RGB uint8, m - маска. Считается только участок вокруг маски."""
    import torch
    f = net(); ys, xs = np.where(m); y0, x0, y1, x1 = max(0, ys.min()-pad), max(0, xs.min()-pad), min(im.shape[0], ys.max()+pad), min(im.shape[1], xs.max()+pad); a, k = im[y0:y1, x0:x1], m[y0:y1, x0:x1].astype(np.uint8); s = min(1., 1100/max(a.shape[:2])); h, w = a.shape[:2]
    if s < 1: a, k = cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.resize(k, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
    H, W = -a.shape[0] % 8, -a.shape[1] % 8; A, K = [cv2.copyMakeBorder(z, 0, H, 0, W, cv2.BORDER_REFLECT) for z in (a, k)]
    with torch.no_grad(): o = f(torch.from_numpy(A.copy()).permute(2, 0, 1)[None].float()/255, torch.from_numpy(K)[None, None].float())
    o = (o[0].permute(1, 2, 0).numpy().clip(0, 1)*255).round().astype(np.uint8)[:a.shape[0], :a.shape[1]]; o = cv2.resize(o, (w, h), interpolation=cv2.INTER_CUBIC) if s < 1 else o; r = im.copy(); q = r[y0:y1, x0:x1]; q[m[y0:y1, x0:x1]] = o[m[y0:y1, x0:x1]]; return r
