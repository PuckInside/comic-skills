"""Режим комикса: python tests/test_comic.py
Обычная реплика проходит приёмку, тесная проходит весь порядок: вариант короче, кегль, бабл больше. Мангу, вебтун и чужую письменность режим не берёт."""
from helpers import *
import comic as M

def scene(h=700, grey=False):
    im = np.full((h, 1000, 3), (150,)*3 if grey else (120, 170, 210), np.uint8); cv2.rectangle(im, (20, 20), (980, h-20), K, 4)
    for c, ab, t in (((260, 200), (170, 110), "I think we\nshould go\nhome now"), ((720, 430), (105, 75), 'Funny\nones')): oval(im, c, ab); write(im, t, c, 15, K)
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

def full(r, log, stop, files): return passed(r, log, stop, files)+(['буквы уменьшены'] if 'КРАЙНЯЯ МЕРА' in log else [])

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
    'манга': lambda: stopped('чёрно-белая')(*go([SHORT], scene(grey=True))),
    'чёрно-белый комикс': lambda: passed(*go([SHORT], scene(grey=True), sure=True)),
    'вебтун': lambda: stopped('вебтуна')(*go([SHORT], scene(2600))),
    'иероглифы': lambda: stopped('латинице')(*go(['面白い'])),
}
if __name__ == '__main__': main(cases)
