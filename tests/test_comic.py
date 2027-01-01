"""Режим комикса: python tests/test_comic.py
Обычная реплика проходит приёмку, тесная проходит весь порядок: вариант короче, кегль, бабл больше. Мангу, вебтун и чужую письменность режим не берёт."""
from helpers import *
import comic as M

def scene(h=700, grey=False, second='Funny\nones', cap=15):
    im = np.full((h, 1000, 3), (150,)*3 if grey else (120, 170, 210), np.uint8); cv2.rectangle(im, (20, 20), (980, h-20), K, 4)
    for c, ab, t in (((260, 200), (170, 110), "I think we\nshould go\nhome now"), ((720, 430), (105, 75), second)): oval(im, c, ab); write(im, t, c, 15 if c[0] < 500 else cap, K)
    return im
HUGE = 'Да какие же они всё-таки невероятно прикольные, ты хоть сама понимаешь, о чём сейчас говоришь и кому это рассказываешь?!'
LONG, SHORT = 'Да какие же они всё-таки прикольные, ты хоть понимаешь, о чём говоришь?!', 'Прикольные они'

def go(second, im=None, first='Думаю, нам уже пора идти домой', **k):
    d = tempfile.mkdtemp(); Image.fromarray(scene() if im is None else im).save(f'{d}/p.png'); stop = ''; r = None
    with contextlib.redirect_stdout(io.StringIO()) as log:
        try: r = M.comic(f'{d}/p.png', [(first, (260, 120)), (*second[:1], (720, 375), *second[1:])], out=f'{d}/o', lang='ru', **k)
        except SystemExit as e: stop = str(e)
    return r, log.getvalue(), stop, sorted(os.listdir(d))

def passed(r, log, stop, files): return [] if r and r['ok'] and 'o_ru.png' in files else [stop or log[-400:]]
def draft(word):
    def f(r, log, stop, files): return [] if r and not r['ok'] and 'o_ru_ЧЕРНОВИК.png' in files and 'o_ru.png' not in files and word in log else [stop or log[-400:]]
    return f
def stopped(word): return lambda r, log, stop, files: [] if word in stop else [f'не остановился: {stop}']
def redrawn(r, log, stop, files): return passed(r, log, stop, files)+([] if any('объяснение' in f for f in files) and 'ПРЕДУПРЕДИ' in log else ['нет объяснительной'])

def bold():
    """В жирном Comic Relief ширина «ю» и «о» из файла меньше самих букв: следующий знак ложился поверх."""
    bad = []
    for w in (400, 700):
        f = M.T._font(f'comic-relief:{w}', 1000)
        for ch in 'абвгдеёжзийклмнопрстуфхцчшщъыьэюяАБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ':
            g = f.pick(ch); over = g.getbbox(ch, anchor='ls')[2]-g.getlength(ch)
            if over > 45: bad.append(f'{w}: «{ch}» шире своего места на {over/10:.0f}%')      # у «Т» перекладина свисает на 3.5% так и задумано
    return bad

def full(r, log, stop, files): return passed(r, log, stop, files)+(['буквы уменьшены'] if 'КРАЙНЯЯ МЕРА' in log else [])

def said(word, *no):
    return lambda r, log, stop, files: passed(r, log, stop, files)+([] if word in log else [f'нет «{word}»: {log[-400:]}'])+[f'лишнее «{w}»' for w in no if w in log]
def measure():
    """Замер высоты строк по пикселям: должен замечать мелкие буквы и не путаться от курсива, ударений и тесных строк."""
    bad = []
    for t in ('Sorry, sniffle\nawful waffle', 'Прости, я знаю\nпричин плакать', 'SÍ, QUÉ BUENO\nESTÉS AQUÍ', 'ДА БЕЗ ПРОБЛЕМ\nПРИСАЖИВАЙСЯ'):
        h = []
        for cap in (14, 11.2): im = np.full((200, 500, 3), 255, np.uint8); write(im, t, (250, 100), cap, K, R=99); h.append(np.median(M._xh(im.min(2) < 165)))
        bad += [] if .72 < h[1]/h[0] < .88 else [f'{t!r}: {h[1]/h[0]:.2f} вместо 0.80']
    return bad

def cases(): return {
    'обычная': lambda: passed(*go([SHORT])),
    'берёт вариант короче': lambda: passed(*go([[LONG, SHORT]])),
    'не влезло - черновик': lambda: draft('перефразируй короче')(*go([LONG])),
    'перевод пользователя - спросить': lambda: draft('СПРОСИ пользователя')(*go([LONG], yours=True)),
    'кегль раньше перефраза нельзя': lambda: stopped('уменьшать рано')(*go([[LONG, LONG[3:]], dict(shrink=True)])),
    'бабл раньше перефраза нельзя': lambda: stopped('переделывать бабл рано')(*go([[LONG]*3, dict(shrink=True, redraw=True)])),
    'бабл раньше кегля нельзя': lambda: stopped('сначала shrink')(*go([LONG, dict(redraw=True)], yours=True)),
    'перевод пользователя без спроса не мельчить': lambda: stopped('предложи ему')(*go([LONG, dict(shrink=True)], yours=True)),
    'влез вариант короче - кегль не тронут': lambda: full(*go([[HUGE, LONG, SHORT], dict(shrink=True)])),
    'мельче только тесная': lambda: passed(*go([LONG, dict(shrink=True, redraw=True, refused=True)], yours=True)),
    'бабл больше и объяснительная': lambda: redrawn(*go([HUGE, dict(shrink=True, redraw=True, refused=True)], yours=True)),
    'кегль один на всех': lambda: said('заметь', 'исключение')(*go([SHORT], scene(cap=24))),
    'крик крупнее': lambda: said('причина: крик', 'размер не изменён', 'заметь')(*go([SHORT, dict(why='крик')], scene(cap=24))),
    'слипшиеся буквы не крик': lambda: said('один на всю страницу', 'заметь')(*go([SHORT], scene(second='I know\nsniffle'))),
    'общий кегль страниц, крик крупнее': lambda: said('исключение: «Прикольные они» 1', 'размер не изменён')(*go([SHORT, dict(why='крик')], scene(cap=24), cap=14)),
    'своя высота без причины нельзя': lambda: stopped('кегль на странице один')(*go([SHORT, dict(cap=20)])),
    'замер высоты': measure,
    'жирные буквы не налезают': bold,
    'манга': lambda: stopped('чёрно-белая')(*go([SHORT], scene(grey=True))),
    'чёрно-белый комикс': lambda: passed(*go([SHORT], scene(grey=True), sure=True)),
    'вебтун': lambda: stopped('вебтуна')(*go([SHORT], scene(2600))),
    'иероглифы': lambda: stopped('латинице')(*go(['面白い'])),
}
if __name__ == '__main__': main(cases)
