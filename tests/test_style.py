"""Стиль надписи на рисованных примерах с известным ответом: python tests/test_style.py
Короткие баблы строчными: размер, регистр и толщина как в оригинале, ложного жирного нет, настоящий жирный остаётся.
Звуки: пробел между словами, хвост буквы за рамкой area. Надпись в несколько строк под углом: строки на местах оригинала."""
import os, sys, io, math, contextlib, tempfile
import numpy as np, cv2
sys.dont_write_bytecode = True
sys.path.insert(0, os.environ.get('SCRIPTS') or os.path.join(os.path.dirname(os.path.abspath(__file__)), '../plugins/comic-typeset/skills/comic-typeset/scripts'))
from PIL import Image, ImageDraw
import page as P, typeset as T, bubble as U

def write(im, text, c, cap, col, weight=440, rot=0.):
    """Надпись встроенным шрифтом: высота заглавной cap, середина c."""
    S = 6; b = T._font(f'hand:{weight}', 100).pick('Н').getbbox('Н', anchor='ls'); F = T._font(f'hand:{weight}', 100*cap*S/-b[1]); H, W = im.shape[:2]; R = 170; a = Image.new('L', (2*R*S, 2*R*S)); d = ImageDraw.Draw(a); L = text.split('\n')
    for i, t in enumerate(L):
        x = R*S-F.getlength(t)/2; y = R*S+(.5+1.5*(i-(len(L)-1)/2))*cap*S
        for f, u, q in F.runs(t): d.text((x, y), u, font=f, fill=255, anchor='ls', direction=q); x += f.getlength(u)
    a = np.array(a.rotate(rot, Image.BICUBIC).resize((2*R, 2*R), Image.LANCZOS))/255.; T._blend(im, a.astype(np.float32), int(c[0]-R), int(c[1]-R), col)

def run(im, **k):
    d = tempfile.mkdtemp(); Image.fromarray(im).save(f'{d}/p.png'); got = {}; fp = U.fit_page; U.fit_page = lambda *a, **q: got.setdefault('r', fp(*a, **q))
    try:
        with contextlib.redirect_stdout(io.StringIO()) as log: pg, _ = P.run(f'{d}/p.png', out=f'{d}/o', noise=None, sheet=False, lang='en', **k)
    finally: U.fit_page = fp
    return np.array(Image.open(f'{d}/o_clean.png').convert('L')).astype(int), np.array(Image.open(f'{d}/o_en.png').convert('L')).astype(int), pg, log.getvalue(), got.get('r')

def bubbles(items, cap=13):
    """items: (текст оригинала, перевод, белым по чёрному, вес)"""
    im = np.full((760, 900, 3), (150, 170, 190), np.uint8); text = []
    for i, (src, dst, dark, w) in enumerate(items):
        c = 160+290*(i % 3), 130+230*(i//3)
        if dark: cv2.rectangle(im, (c[0]-100, c[1]-60), (c[0]+100, c[1]+60), (0,)*3, -1)
        else: cv2.circle(im, c, 88, (255,)*3, -1, cv2.LINE_AA)
        write(im, src, c, cap, (255,)*3 if dark else (10,)*3, w); text.append((dst, c))
    return run(im, text=text)

def style(items, bold=()):
    _, _, pg, log, r = bubbles(items); bad = []; w = int(log.split('hand:')[1].split(',')[0])
    if 'строчные' not in log: bad.append('строчные приняты за заглавные')
    if abs(pg.cap-13) > 1.4: bad.append(f'размер {pg.cap:.1f} вместо 13')
    if abs(w-440) > 75: bad.append(f'вес {w} вместо 440')
    for (src, *_), (t, *_) in zip(items, pg.I):
        if ('#' in t or '*' in t) != (src in bold): bad.append(f"{src!r}: {'лишний' if src not in bold else 'потерян'} жирный")
    return bad

def caps(items):
    _, _, pg, log, _ = bubbles(items); return ([] if 'заглавные' in log else ['заглавные приняты за строчные'])+([] if abs(pg.cap-13) < 1.4 else [f'размер {pg.cap:.1f} вместо 13'])

def rows(clean, out, rot, c, R=75):
    """Строки перевода после поворота обратно: [(верх, низ, лево, право)]"""
    d = np.clip(clean-out, 0, 255).astype(np.uint8); M = cv2.getRotationMatrix2D(c, -rot, 1.); a = cv2.warpAffine(d, M, d.shape[::-1])[int(c[1]-R):int(c[1]+R), int(c[0]-R):int(c[0]+R)] > 90
    y = np.where(a.sum(1) > 0)[0]; g = np.split(y, np.where(np.diff(y) > 1)[0]+1) if len(y) else []; return [(q[0], q[-1], *np.where(a[q[0]:q[-1]+1].any(0))[0][[0, -1]]) for q in g if len(q) > 2]

def words(a):
    x = np.where(a.any(0))[0]; g = np.sort(np.diff(x)-1)[::-1]; return g[0], g[1]

def sign(rot, low=True):
    im = np.full((420, 600, 3), (150, 90, 60), np.uint8); c = (300, 210); box = cv2.boxPoints((c, (220, 150), -rot)); cv2.fillPoly(im, [np.int32(box)], (240, 236, 232))
    src = 'Маме\nот меня\n+ Папы'; write(im, src if low else src.upper(), c, 15, (20,)*3, 440, rot); area = [tuple(p) for p in cv2.boxPoints((c, (180, 120), -rot))]
    clean, out, _, log, _ = run(im, sfx=[dict(text='To Mom/from me/+ Dad', area=area, color='black')]); bad = []; r = rows(clean, out, rot, c); r0 = rows(np.full_like(clean, 236), im[..., 1].astype(int), rot, c)
    if (clean[cv2.fillPoly(np.zeros(clean.shape, np.uint8), [np.int32(cv2.boxPoints((c, (200, 130), -rot)))], 1) > 0] < 215).any(): bad.append('остались следы оригинала')
    if len(r) != 3: return bad+[f'строк {len(r)} вместо 3 ({log.strip().splitlines()[-2][:90]})']
    if low and not (out < 90).any(): bad.append('текста нет')
    e = max(abs((a[2]+a[3])/2-(b[2]+b[3])/2) for a, b in zip(r, r0)) if len(r0) == 3 else 0
    if e > 9: bad.append(f'строка съехала на {e:.0f}px')
    return bad

def sound(kind):
    im = np.full((300, 700, 3), 245, np.uint8); write(im, 'ГЛАВА 14', (350, 150), 38, (15,)*3, 700); y, x = np.where(im[..., 0] < 120); x0, y0, x1, y1 = int(x.min()), int(y.min()), int(x.max()), int(y.max())
    cut = 5 if kind == 'обрезан низ' else -8; clean, out, _, log, _ = run(im, sfx=[dict(text='PART 14', orig='', style='hand' if kind != 'кисть' else 'brush', dry=-1, area=(x0-9, y0-9, x1+9, y1-cut), color='black')] if kind != 'кисть' else [dict(text='GO ON', orig='', style='brush', area=(x0-9, y0-9, x1+9, y1+9), color='black')]); bad = []
    g, g2 = words(clean-out > 90)
    if g < 10 or g < 1.6*g2: bad.append(f'пробел не виден (просвет {g}px, между буквами {g2}px)')
    if (clean < 215).any(): bad.append('остались следы оригинала')
    return bad

CASES = {
    'короткие белые баблы': lambda: style([('Можно\nя к себе?\nМы ведь\nуже всё?', "Can I go?", 0, 440), ('Иди-\nиди.', 'Go on, go.', 0, 440), ('Мы и\nвдвоём\nне заску-\nчаем.', "We won't get bored.", 0, 440), ('Развле-\nкайтесь.', 'Have fun.', 0, 440), ('И ты\nтоже!', 'You too!', 0, 440), ('Пока.', 'Bye.', 0, 440)]),
    'мало текста на чёрном': lambda: style([('Скука\nсмертная.', 'Bored to death.', 1, 440), ('Даже в школе\nвеселее.', 'Even school is more fun.', 1, 440), ('Не\nподходит.', "Doesn't fit.", 1, 440), ('Ага!', 'Aha!', 1, 440)]),
    'три плашки': lambda: style([('Ненавижу\nРождество.', 'I hate Christmas.', 1, 440), ('Хорошо хоть мама\nс папой не такие\nхмурые, как обычно.', "At least Mom and Dad aren't as gloomy.", 1, 440), ('Господи,\nидите уже\nв спальню.', 'God, get a room already.', 1, 440)]),
    'настоящий жирный': lambda: style([('Можно\nя к себе?\nМы ведь\nуже всё?', "Can I go?", 0, 440), ('Хватит\nорать!', 'Stop yelling!', 0, 800), ('Мы и\nвдвоём\nне заску-\nчаем.', "We won't get bored.", 0, 440)], bold=('Хватит\nорать!',)),
    'заглавные со скобками': lambda: caps([('НУ (ЛАДНО)\nПОШЛИ!', 'OK (FINE), GO!', 0, 440), ('ЭЙ, СТОЙ!\nЩУКИН!', 'HEY, STOP!', 0, 440), ('ДА.', 'YES.', 1, 440)]), 'заглавные': lambda: caps([('МОЖНО\nЯ К СЕБЕ?\nМЫ ВЕДЬ\nУЖЕ ВСЁ?', 'CAN I GO?', 0, 440), ('ИДИ-\nИДИ.', 'GO ON, GO.', 0, 440)]),
    'звук с пробелом': lambda: sound('пробел'), 'звук кистью с пробелом': lambda: sound('кисть'), 'area режет буквы': lambda: sound('обрезан низ'),
    'бирка под углом 16': lambda: sign(16), 'бирка под углом -12': lambda: sign(-12), 'бирка прямо': lambda: sign(0), 'бирка заглавными': lambda: sign(10, False)}

if __name__ == '__main__':
    n = 0
    for k in sys.argv[1:] or CASES:
        try: bad = CASES[k]()
        except Exception as e: bad = [f'{type(e).__name__}: {e}']
        n += bool(bad); print(f"{'БРАК' if bad else 'ок  '} {k}" + (': '+'; '.join(bad) if bad else ''))
    print(f'брак: {n}'); sys.exit(n > 0)
