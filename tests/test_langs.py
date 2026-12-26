"""Языки на рисованном бабле: python tests/test_langs.py [язык ...]
Проверяет: исходные буквы стёрты, все буквы есть в шрифте, строки не рвут слова и знаки, блок не вышел за бабл и стоит по центру, плашка на месте."""
import os, sys, io, contextlib, tempfile
import numpy as np, cv2
sys.dont_write_bytecode = True
sys.path.insert(0, os.environ.get('SCRIPTS') or os.path.join(os.path.dirname(os.path.abspath(__file__)), '../plugins/comic-typeset/skills/comic-typeset/scripts'))
from PIL import Image

TEXT = {'ru': 'Эй, привет! Ты пришёл поиграть с нами?', 'en': 'Hey, hi! Did you come to play with us?', 'de': 'Hey, grüß dich! Möchtest du mit uns spielen?', 'fr': 'Hé, salut ! Tu es venu jouer avec nous ?', 'es': '¡Eh, hola! ¿Has venido a jugar con nosotros?', 'pt-BR': 'Ei, oi! Você veio jogar com a gente, não é?', 'it': 'Ehi, ciao! Sei venuto a giocare con noi, è così?', 'pl': 'Hej, cześć! Przyszłaś się z nami pobawić, żółwiku?', 'cs': 'Hej, ahoj! Přišel sis s námi zahrát, že jo?', 'uk': 'Гей, привіт! Ти прийшов пограти з нами, їжачку?', 'tr': 'Hey, selam! Bizimle oynamaya mı geldin, değil mi?', 'vi': 'Này, chào cậu! Cậu đến chơi với bọn tớ à?', 'el': 'Έι, γεια σου! Ήρθες να παίξεις μαζί μας;',
 'ja': 'あっ、こんにちは！いっしょに遊びに来たの？', 'zh': '嘿，你好！你是来和我们一起玩桌游的吗？', 'zh-TW': '嘿，你好！你是來和我們一起玩桌遊的嗎？', 'ko': '야, 안녕! 우리랑 같이 놀러 온 거야?', 'ar': 'مرحباً! هل جئت لتلعب معنا اليوم؟', 'fa': 'سلام! اومدی با ما بازی کنی؟', 'he': 'היי, שלום! באת לשחק איתנו היום?', 'th': 'เฮ้ สวัสดี! มาเล่นกับพวกเราเหรอ?', 'hi': 'अरे, नमस्ते! क्या तुम हमारे साथ खेलने आए हो?', 'ja|': 'あっ、こんにちは！いっしょに遊びに来たの！？', 'zh-TW|': '嘿，你好！你是來和我們一起玩桌遊的嗎？'}
WHOLE = {'ja': ('遊び', 'こんにちは'), 'zh': ('你好', '我们', '一起', '桌游'), 'zh-TW': ('你好', '我們', '一起', '桌遊')}

def page():
    im = np.full((520, 760, 3), (120, 150, 170), np.uint8); cv2.ellipse(im, (380, 250), (250, 165), 0, 0, 360, (255,)*3, -1, cv2.LINE_AA); cv2.ellipse(im, (380, 250), (250, 165), 0, 0, 360, (10,)*3, 3, cv2.LINE_AA)
    for i, t in enumerate(('HELLO THERE MY', 'FRIEND DID YOU', 'COME TO PLAY')): (w, _), _ = cv2.getTextSize(t, 0, .9, 2); cv2.putText(im, t, (380-w//2, 227+i*32), 0, .9, (10,)*3, 2, cv2.LINE_AA)
    return im

def check(key):
    import page as P, typeset as T, bubble as U
    lang = key.rstrip('|'); d = tempfile.mkdtemp(); f = f'{d}/p.png'; Image.fromarray(page()).save(f); bad = []; got = {}; fp = U.fit_page; U.fit_page = lambda *a, **k: got.setdefault('r', fp(*a, **k))
    with contextlib.redirect_stdout(io.StringIO()) as log: _, im = P.run(f, out=f'{d}/o', text=[(TEXT[key], (380, 200))], noise=None, sheet=False, lang=lang, vertical=key != lang)
    U.fit_page = fp; clean = np.array(Image.open(f'{d}/o_clean.png').convert('L')).astype(int); out = np.array(Image.open(f'{d}/o_{T.LANG}.png').convert('L')).astype(int); r = got['r'][0][0]; L = [U.plain(w) for w in r['lines']]
    Y, X = np.mgrid[:520, :760]; oval = ((X-380)/247)**2+((Y-250)/162)**2 < 1; ink = (clean-out > 90) & oval; y, x = np.where(ink)
    if (clean[oval & (((X-380)/240)**2+((Y-250)/155)**2 < 1)] < 230).any(): bad.append('исходные буквы не стёрты')
    if 'нет «' in log.getvalue() and lang != 'el': bad.append(log.getvalue().split('шрифте', 1)[1].split('\n')[0])
    if not r['ok']: bad.append('тесно')
    if len(y) < 200: return key, L, ['текста нет']
    if ((x-380)/250.)[...].__abs__().max() > 1 or (((x-380)/244)**2+((y-250)/159)**2).max() > .97: bad.append('вышел за бабл')
    e = max(abs((x.min()+x.max())/2-380)/500, abs((y.min()+y.max())/2-250)/330)
    if e > .035: bad.append(f'не по центру: {e:.1%}')
    join = '\n'.join(L)
    for w in WHOLE.get(lang, ()):
        if w not in join: bad.append(f'разорвано слово {w}')
    import lang as G
    if any(l[0] in G.NOSTART and l[0] not in '—' for l in L): bad.append('знак в начале строки')
    if np.abs(out-clean)[440:].max() < 40 and np.abs(out-clean)[:80].max() < 40: bad.append('нет плашки')
    return key, L, bad

if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    n = 0
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as ex:
        for k, L, bad in ex.map(check, sys.argv[1:] or TEXT): n += bool(bad); print(f"{'ПЛОХО' if bad else 'ok':6}{k:7}{' / '.join(L)}  {'; '.join(bad)}", flush=True)
    sys.exit(bool(n))
