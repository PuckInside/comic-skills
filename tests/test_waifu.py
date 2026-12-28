"""waifu2x: python tests/test_waifu.py
Шум убирается на каждой странице и всегда на уровне 3; размер меняется только по scale=2, текст при этом стоит там же."""
from helpers import *
import enhance as E, manga as M

bad = 0
def check(name, ok, note=''):
    global bad; bad += not ok; print('ок   ' if ok else 'ПЛОХО', name, note)

d = tempfile.mkdtemp(); im = np.full((420, 600, 3), (150, 170, 190), np.uint8); oval(im, (300, 200), (150, 80)); write(im, 'HELLO THERE', (300, 200), 13, K)
dirty = cv2.imdecode(cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 35])[1], 1); Image.fromarray(dirty).save(f'{d}/p.png'); t = [('Привет!', (300, 165))]
used = []; real = E._run; E._run = lambda a, name, *k, **q: used.append(name) or real(a, name, *k, **q)
def page(fn, *a, **k):
    used.clear()
    with contextlib.redirect_stdout(io.StringIO()) as log: fn(f'{d}/p.png', *a, **k)
    return log.getvalue(), list(used)
def get(n): return Image.open(f'{d}/{n}.png')

log, u = page(P.run, out=f'{d}/a', lang='ru', text=t); check('без опций: шум 3, без увеличения', u == ['noise3_model'], u); check('   видно в выводе', 'waifu2x: шум 3' in log); check('   размер прежний', get('a_ru').size == get('a_clean').size == (600, 420))
ring = np.s_[110:290, 135:465]; e0, e1 = [np.abs(np.array(a.convert('RGB')).astype(int)[ring]-im.astype(int)[ring])[:30].mean() for a in (get('p'), get('a_clean'))]; check('   грязь у контура убрана', e1 < .8*e0, f'{e0:.1f} -> {e1:.1f}')
log, u = page(P.run, out=f'{d}/b', lang='ru', text=t, scale=2); check('scale=2: чистка и увеличение', u.count('noise3_model') == 1 and set(u) == {'noise3_model', 'scale2.0x_model'}, u); check('   вдвое больше, тайп и клин', get('b_ru').size == get('b_clean').size == (1200, 840)); check('   запись об ИИ цела', 'AI (Claude)' in get('b_ru').info.get('Comment', ''))
a, b = np.array(get('a_ru')).astype(int), np.array(get('b_ru').resize((600, 420), Image.BOX)).astype(int); check('   та же страница', np.abs(a-b).mean() < 1.5, f'{np.abs(a-b).mean():.2f}')
_, u = page(M.scan, out=f'{d}/s'); check('манга, scan: шум 3', u == ['noise3_model'], u)
_, u = page(M.manga, {}, out=f'{d}/m', lang='ru', scale=2); check('манга: шум 3 и вдвое', set(u) == {'noise3_model', 'scale2.0x_model'} and get('m_ru').size == (1200, 840), u)
try: page(P.run, out=f'{d}/c', lang='ru', text=t, scale=3); check('scale=3: отказ', False)
except ValueError: check('scale=3: отказ', True)

print('дефектов:', bad); sys.exit(bad > 0)
