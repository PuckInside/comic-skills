"""Рисованные страницы и запуск скрипта для тестов."""
import os, sys, io, contextlib, tempfile
import numpy as np, cv2
sys.dont_write_bytecode = True
sys.path.insert(0, os.environ.get('SCRIPTS') or os.path.join(os.path.dirname(os.path.abspath(__file__)), '../plugins/comic-typeset/skills/comic-typeset/scripts'))
from PIL import Image, ImageDraw
import page as P, core as T, balloon as U, layout as Y, inpaint as N

W, K, ART = (255,)*3, (10,)*3, (90, 70, 60)

def write(im, text, c, cap, col, weight=440, rot=0., R=170):
    """Надпись встроенным шрифтом: высота заглавной cap, середина c."""
    S = 6; b = T._font(f'hand:{weight}', 100).pick('Н').getbbox('Н', anchor='ls'); F = T._font(f'hand:{weight}', 100*cap*S/-b[1]); a = Image.new('L', (2*R*S, 2*R*S)); d = ImageDraw.Draw(a); L = text.split('\n')
    for i, t in enumerate(L):
        x = R*S-F.getlength(t)/2; y = R*S+(.5+1.5*(i-(len(L)-1)/2))*cap*S
        for f, u, q in F.runs(t): d.text((x, y), u, font=f, fill=255, anchor='ls', direction=q); x += f.getlength(u)
    a = np.array(a.rotate(rot, Image.BICUBIC).resize((2*R, 2*R), Image.LANCZOS))/255.; T._blend(im, a.astype(np.float32), int(c[0]-R), int(c[1]-R), col)

def oval(im, c, ab, line=3): cv2.ellipse(im, c, ab, 0, 0, 360, W, -1, cv2.LINE_AA); line and cv2.ellipse(im, c, ab, 0, 0, 360, K, line, cv2.LINE_AA)

def plainfill(im, m, pad=160): return cv2.inpaint(im, m.astype(np.uint8), 5, cv2.INPAINT_TELEA)      # вместо нейросети: в тестах важно место, а не красота фона

def run(im, lang='ru', net=False, **k):
    """-> клин, готовая страница, вывод, уложенные реплики, запись в данных файла"""
    d = tempfile.mkdtemp(); Image.fromarray(im).save(f'{d}/p.png'); got = {}; fp, nf = Y.page, N.fill; Y.page = lambda *a, **q: got.setdefault('r', fp(*a, **q)); N.fill = nf if net else plainfill
    try:
        with contextlib.redirect_stdout(io.StringIO()) as log: P.run(f'{d}/p.png', out=f'{d}/o', lang=lang, **k)
    finally: Y.page, N.fill = fp, nf
    r = Image.open(f'{d}/o_{lang}.png'); return np.array(Image.open(f'{d}/o_clean.png').convert('RGB')).astype(int), np.array(r.convert('RGB')).astype(int), log.getvalue(), got['r'][0] if 'r' in got else None, r.info.get('Comment', '')

def main(cases):
    """Все случаи параллельно; код возврата - есть ли брак."""
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as ex: R = list(ex.map(_one, [(cases.__module__, k) for k in sys.argv[1:] or cases()]))
    for k, bad in R: print(f"{'БРАК' if bad else 'ок  '} {k}"+(': '+'; '.join(bad) if bad else ''))
    n = sum(bool(b) for _, b in R); print(f'брак: {n}'); sys.exit(n > 0)

def _one(a):
    m = sys.modules['__main__']
    try: return a[1], m.cases()[a[1]]()
    except Exception as e: return a[1], [f'{type(e).__name__}: {e}']
