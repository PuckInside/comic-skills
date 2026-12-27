"""Реплики на рисованных страницах с известным ответом: python tests/test_places.py [случай ...]
Место: сросшиеся баблы, бабл в белом поле, бабл за рамкой, две реплики в одном бабле, крик. Стиль: регистр, размер, толщина, жирный."""
from helpers import *

def joined(dx, dy):
    """Сросшиеся баблы: текст стоит в центре своего целого овала, а не отъезжает от стыка."""
    im = np.full((620, 760, 3), ART, np.uint8); a, b = (330, 220), (330+dx, 220+dy)
    for c in (a, b): cv2.ellipse(im, c, (122, 90), 0, 0, 360, K, 6, cv2.LINE_AA)
    for c in (a, b): cv2.ellipse(im, c, (120, 88), 0, 0, 360, W, -1, cv2.LINE_AA)
    write(im, 'WHEN YOU SAID\nYOU WANTED', a, 13, K); write(im, 'IT DID NOT\nFEEL LIKE IT', b, 13, K); *_, r, _ = run(im, text=[('Ты сказал, что хочешь меня узнать', (a[0], a[1]+28)), ('Мне так вовсе не показалось', (b[0], b[1]+28))])
    e = [np.hypot(q['x']-c[0], q['y']-c[1]) for q, c in zip(r, (a, b))]; return [] if max(e) < 5 else [f'текст отъехал на {e[0]:.0f} и {e[1]:.0f}px']

def gutter(side):
    """Панель без рамки, бабл открыт в белое поле: середина видимой части."""
    im = np.full((700, 900, 3), 255, np.uint8); im[60:640, 60:840] = ART; ab = (120, 70) if side == 'top' else (96, 57); c = dict(top=(400, 90), right=(802, 330), left=(98, 330))[side]; oval(im, c, ab, 0)
    v = np.zeros((700, 900), np.uint8); cv2.ellipse(v, c, ab, 0, 0, 360, 1, -1); y, x = np.where(v[60:640, 60:840]); want = np.array([x.mean()+60, y.mean()+60]); write(im, 'HELLO\nTHERE', want, 13, K); *_, r, _ = run(im, text=[('Привет вам!', tuple(want+[0, 24]))])
    d = np.array([r[0]['x'], r[0]['y']])-want; return [] if np.abs(d).max() < 7 else [f'сдвиг {d[0]:+.0f},{d[1]:+.0f}px']

def framed():
    """Рамка чёрная, бабл за ней спрятан: центр целого овала."""
    im = np.full((700, 900, 3), 255, np.uint8); im[60:640, 60:840] = ART; oval(im, (400, 110), (150, 90)); im[:60] = 255; cv2.rectangle(im, (60, 60), (840, 640), K, 5)
    write(im, 'HELLO\nTHERE', (400, 135), 13, K); *_, r, _ = run(im, text=[('Привет вам!', (400, 165))]); d = r[0]['y']-110; return [] if abs(d) < 9 else [f'сдвиг {d:+.0f}px']

def pair():
    im = np.full((600, 700, 3), ART, np.uint8); oval(im, (350, 300), (170, 190)); A, B = (410, 220), (285, 350); write(im, 'ЧТО ЖЕ\nЭТО', A, 13, K); write(im, 'ГОРА\nУПАЛА', B, 13, K)
    *_, r, _ = run(im, text=[('Что же это', A), ('Гора упала', B)]); d = [np.hypot(q['x']-c[0], q['y']-c[1]) for q, c in zip(r, (A, B))]; return [] if max(d) < 22 else [f'реплики съехали на {d[0]:.0f} и {d[1]:.0f}px']

def shape():
    """Форма блока повторяет овал: края короче середины, вокруг воздух, слова без нужды не рвутся."""
    im = np.full((520, 760, 3), ART, np.uint8); oval(im, (380, 250), (230, 150)); write(im, 'I KEPT SURFING AND\nEVEN MADE NEW FRIENDS\nBUT IT DID NOT', (380, 250), 14, K)
    *_, r, _ = run(im, text=[('Я продолжал кататься и даже завёл новых друзей. Но всё было уже не то.', (380, 210))]); q = r[0]; n = [sum(len(w[0][0]) for w in L) for L in q['lines']]; bad = [] if q['air'] >= 1.5 else [f"воздуха {q['air']:.1f} высоты буквы"]
    return bad+([] if max(n[0], n[-1]) < max(n) else [f'край длиннее середины: {n}'])+([] if len(n) >= 3 else [f'строк {len(n)}'])

def shout():
    """Крик не уменьшает остальные реплики."""
    im = np.full((600, 900, 3), ART, np.uint8); L = [('ПРИВЕТ\nТЕБЕ', (150, 130)), ('И ТЕБЕ\nТОЖЕ', (450, 130)), ('ПОШЛИ\nДОМОЙ', (750, 130))]
    for t, c in L: oval(im, c, (76, 56), 0); write(im, t, c, 13, K)
    oval(im, (450, 430), (130, 70), 0); write(im, 'ЧТО?!', (450, 430), 40, K, 700); text = [('Приветствую тебя', L[0][1]), ('И тебе тоже', L[1][1]), ('Пошли домой', L[2][1])]
    a = run(im, text=text)[3]; b = run(im, text=text+[('Свидание?!', (450, 385))])[3]; d = b[0]['cap']/a[0]['cap']; return ([] if d > .97 else [f'остальные реплики уменьшились до {d:.0%}'])+([] if b[3]['cap'] > 1.5*b[0]['cap'] else ['крик не крупнее реплик'])

def cap():
    """Заданная высота буквы ставится точно и не трогает остальных."""
    im = np.full((400, 800, 3), ART, np.uint8)
    for x in (200, 600): oval(im, (x, 200), (150, 100)); write(im, 'HELLO\nTHERE', (x, 200), 13, K)
    *_, r, _ = run(im, text=[('Привет всем вам', (200, 240)), ('И тебе привет', (600, 240), dict(cap=18))]); return [] if abs(r[1]['cap']-18) < .3 and abs(r[0]['cap']-13) < 1.2 else [f"высота {r[1]['cap']:.1f} и {r[0]['cap']:.1f}"]

def miss():
    im = np.full((420, 700, 3), 255, np.uint8); oval(im, (200, 200), (120, 70)); write(im, 'HELLO\nTHERE', (200, 200), 13, K); cv2.circle(im, (500, 200), 3, K, -1); return [] if 'ТОЧКА МИМО' in run(im, text=[('Совсем не туда попали', (500, 215))])[2] else ['нет предупреждения']

def bubbles(items):
    im = np.full((760, 900, 3), (150, 170, 190), np.uint8); text = []
    for i, (src, dst, dark, w) in enumerate(items):
        c = 160+290*(i % 3), 130+230*(i//3); cv2.rectangle(im, (c[0]-100, c[1]-60), (c[0]+100, c[1]+60), (0,)*3, -1) if dark else cv2.circle(im, c, 88, W, -1, cv2.LINE_AA); write(im, src, c, 13, W if dark else K, w); text.append((dst, c))
    return run(im, lang='en', text=text)

def style(items, low, bold=()):
    """Регистр, размер и толщина как в оригинале; жирной остаётся только жирная реплика."""
    _, _, log, r, _ = bubbles(items); w = int(log.split('hand:')[1].split(',')[0]); size = float(log.split('в оригинале ')[1].split(')')[0]); bad = [] if ('строчные' in log) == low else ['регистр не тот']
    if abs(size-13) > 1.4: bad.append(f'размер {size:.1f} вместо 13')
    if abs(w-440) > 75: bad.append(f'вес {w} вместо 440')
    for (src, *_), q in zip(items, r):
        if any(x[0][1] for L in q['lines'] for x in L) != (src in bold): bad.append(f"{src!r}: {'лишний' if src not in bold else 'потерян'} жирный")
    return bad

def cases():
    return {'сросшиеся наискось': lambda: joined(118, 128), 'сросшиеся сбоку': lambda: joined(205, 40), 'сросшиеся сверху': lambda: joined(-30, 150), 'поле сверху': lambda: gutter('top'), 'поле справа': lambda: gutter('right'), 'поле слева': lambda: gutter('left'), 'чёрная рамка: целый овал': framed, 'две реплики в бабле': pair,
        'форма блока': shape, 'крик': shout, 'своя высота буквы': cap, 'точка мимо бабла': miss,
        'короткие белые баблы': lambda: style([('Можно\nя к себе?\nМы ведь\nуже всё?', 'Can I go?', 0, 440), ('Иди-\nиди.', 'Go on, go.', 0, 440), ('Мы и\nвдвоём\nне заску-\nчаем.', "We won't get bored.", 0, 440), ('Развле-\nкайтесь.', 'Have fun.', 0, 440), ('И ты\nтоже!', 'You too!', 0, 440), ('Пока.', 'Bye.', 0, 440)], True),
        'мало текста на чёрном': lambda: style([('Скука\nсмертная.', 'Bored to death.', 1, 440), ('Даже в школе\nвеселее.', 'Even school is more fun.', 1, 440), ('Не\nподходит.', "Doesn't fit.", 1, 440), ('Ага!', 'Aha!', 1, 440)], True),
        'настоящий жирный': lambda: style([('Можно\nя к себе?\nМы ведь\nуже всё?', 'Can I go?', 0, 440), ('Хватит\nорать!', 'Stop yelling!', 0, 800), ('Мы и\nвдвоём\nне заску-\nчаем.', "We won't get bored.", 0, 440)], True, ('Хватит\nорать!',)),
        'заглавные': lambda: style([('МОЖНО\nЯ К СЕБЕ?\nМЫ ВЕДЬ\nУЖЕ ВСЁ?', 'CAN I GO?', 0, 440), ('ИДИ-\nИДИ.', 'GO ON, GO.', 0, 440)], False)}

if __name__ == '__main__': main(cases)
