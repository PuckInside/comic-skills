"""Правила языков перевода: письмо, шрифт по умолчанию, переносы, направление, размер строки."""
import re, unicodedata as ud

# письмо: (диапазоны, подмножества Fontsource, где искать букву, шрифт по умолчанию, запасной)
S = {
 'cyrl': ('\u0400-\u052f\u1c80-\u1c8f\u2de0-\u2dff\ua640-\ua69f', ('cyrillic', 'cyrillic-ext'), 'hand', 'noto-sans'),
 'grek': ('\u0370-\u03ff\u1f00-\u1fff', ('greek', 'greek-ext'), 'playpen-sans', 'noto-sans'),
 'hebr': ('\u0590-\u05ff\ufb1d-\ufb4f', ('hebrew',), 'playpen-sans-hebrew', 'noto-sans-hebrew'),
 'arab': ('\u0600-\u06ff\u0750-\u077f\u0870-\u08ff\ufb50-\ufdff\ufe70-\ufeff', ('arabic',), 'playpen-sans-arabic', 'noto-sans-arabic'),
 'deva': ('\u0900-\u097f\ua8e0-\ua8ff\u1cd0-\u1cff', ('devanagari',), 'playpen-sans-deva', 'noto-sans-devanagari'),
 'beng': ('\u0980-\u09ff', ('bengali',), 'noto-sans-bengali', None), 'guru': ('\u0a00-\u0a7f', ('gurmukhi',), 'noto-sans-gurmukhi', None),
 'gujr': ('\u0a80-\u0aff', ('gujarati',), 'noto-sans-gujarati', None), 'taml': ('\u0b80-\u0bff', ('tamil',), 'noto-sans-tamil', None),
 'telu': ('\u0c00-\u0c7f', ('telugu',), 'noto-sans-telugu', None), 'knda': ('\u0c80-\u0cff', ('kannada',), 'noto-sans-kannada', None),
 'mlym': ('\u0d00-\u0d7f', ('malayalam',), 'noto-sans-malayalam', None), 'sinh': ('\u0d80-\u0dff', ('sinhala',), 'noto-sans-sinhala', None),
 'thai': ('\u0e00-\u0e7f', ('thai',), 'playpen-sans-thai', 'noto-sans-thai'), 'laoo': ('\u0e80-\u0eff', ('lao',), 'noto-sans-lao', None),
 'mymr': ('\u1000-\u109f', ('myanmar',), 'noto-sans-myanmar', None), 'khmr': ('\u1780-\u17ff', ('khmer',), 'noto-sans-khmer', None),
 'geor': ('\u10a0-\u10ff\u1c90-\u1cbf', ('georgian',), 'noto-sans-georgian', None), 'armn': ('\u0530-\u058f', ('armenian',), 'noto-sans-armenian', None), 'ethi': ('\u1200-\u137f', ('ethiopic',), 'noto-sans-ethiopic', None),
 'hang': ('\u1100-\u11ff\u3130-\u318f\uac00-\ud7af', ('korean',), 'gaegu', 'noto-sans-kr'),
 'kana': ('\u3040-\u30ff\u31f0-\u31ff\uff66-\uff9f', ('japanese',), 'zen-maru-gothic', 'noto-sans-jp'),
 'hani': ('\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\ufe30-\ufe4f\uff00-\uff65\uffe0-\uffef', ('chinese-simplified', 'chinese-traditional', 'japanese', 'korean'), 'noto-sans-sc', 'noto-sans-sc'),
}
_R = [(k, re.compile(f'[{v[0]}]')) for k, v in S.items()]
LATIN = ('latin', 'latin-ext', 'vietnamese', 'extra', 'math', 'symbols')
HAN = {'ja': ('zen-maru-gothic', 'noto-sans-jp'), 'zh-hant': ('noto-sans-tc', 'noto-sans-tc'), 'zh': ('noto-sans-sc', 'noto-sans-sc'), 'ko': ('gaegu', 'noto-sans-kr')}
TRAD = set('們這個為說會來時對沒嗎還過後裡裏麼開關見聽誰讓給東車門問間話請謝當樣實現點學國電氣長頭買賣寫愛嘗試應該確'); SIMP = set('们这个为说会来时对没吗还过后里么开关见听谁让给东车门问间话请谢当样实现点学国电气长头买卖写爱尝试应该确')-TRAD
OF = dict(cyrl='ru', grek='el', hebr='he', arab='ar', deva='hi', beng='bn', guru='pa', gujr='gu', taml='ta', telu='te', knda='kn', mlym='ml', sinh='si', thai='th', laoo='lo', mymr='my', khmr='km', geor='ka', armn='hy', ethi='am', hang='ko', kana='ja', hani='zh', latn='en')
SCRIPT = {v: k for k, v in OF.items()}; SCRIPT.update({k: 'cyrl' for k in 'uk be bg sr mk kk ky mn tg'.split()}); SCRIPT.update({'fa': 'arab', 'ur': 'arab', 'ps': 'arab', 'yi': 'hebr', 'mr': 'deva', 'ne': 'deva', 'zh-hant': 'hani', 'ja': 'kana'})
JOINED = {'arab', 'deva', 'beng', 'guru', 'gujr', 'taml', 'telu', 'knda', 'mlym', 'sinh', 'mymr', 'khmr'}      # буквы срастаются: слово рисуется целиком

def script(ch):
    if ch < '\u0370': return 'latn'
    for k, r in _R:
        if r.match(ch): return k
    return 'latn'

def code(lang):
    """'zh-TW' -> 'zh-hant', 'pt-BR' -> 'pt'."""
    l = lang.lower().replace('_', '-'); return 'zh-hant' if l in ('zh-tw', 'zh-hk', 'zh-mo') or l.startswith('zh-hant') else l.split('-')[0]

def detect(texts):
    """Язык по буквам. Латиницу по буквам не различить: для неё правила английские, пока lang не задан."""
    s = ''.join(texts); n = {}
    for c in s:
        if c.isalpha(): k = script(c); n[k] = n.get(k, 0)+1
    if not n: return 'ru'
    if n.get('kana'): return 'ja'
    k = max(n, key=n.get)
    return ('zh-hant' if sum(c in TRAD for c in s) > sum(c in SIMP for c in s) else 'zh') if k == 'hani' else OF[k]

# ---------- короткие слова: не остаются в конце строки / не начинают строку ----------
W = lambda s: frozenset(s.split())
GLUE = {
 'ru': W('а и но в во на с со к ко у о об от до из за по не ни для без под над при'), 'uk': W('а і й та але в у на з зі із до від по за не ні для без під над при о об про'), 'be': W('а і й але ў у на з са да ад па за не ні для без пад над пры аб'), 'bg': W('а и но в във на с със към у о от до из за по не ни без под над при да се'), 'sr': W('а и али у на с са к о од до из за по не ни без под над при да се'),
 'en': W('a an the and or but of to in on at by for from with as if not my your his her its our their is are am i i\'m'),
 'es': W('a al y e o u ni de del en el la los las un una con por para sin que no se me te le lo su mi tu es'), 'pt': W('a à o os as um uma e ou de do da dos das em no na nos nas com por para sem que não se me te lhe meu seu é'), 'it': W('a al ai e o di del della in nel il lo la i gli le un una con per da dal che non si mi ti ci è'),
 'fr': W('à au aux et ou où de du des en le la les un une avec par pour sans que qui ne je tu il elle on se me te ce ma ta sa mon ton son est'), 'de': W('und oder aber in im an am auf aus bei mit nach von vom zu zum zur für um der die das den dem ein eine einen nicht ich du er sie es wir so'), 'nl': W('en of maar in op aan bij met van naar voor om te de het een niet ik je hij ze we'),
 'pl': W('a i o u w z ze we na do od po za nie dla bez pod nad przy że się'), 'cs': W('a i o u v z s k ve ze na do od po za ne pro bez pod nad při že se si'), 'ro': W('a și sau de la în pe cu din pentru fără un o nu se să că'), 'hu': W('a az és de egy nem hogy ha'), 'tr': W('ve ile bir bu şu o ne çok'), 'sv': W('och men i på av att en ett den det inte jag du'), 'vi': W('và là của ở có không một cái con với để cho'), 'id': W('dan di ke dari yang ini itu tidak aku kau'),
 'el': W('και κι ή αλλά σε στο στη στον στην με από για ο η το οι τα του της των ένα μια δεν μη να θα'), 'he': W('של את עם על אל לא כל גם אם או'), 'ar': W('في من على إلى عن مع لا ما لم لن أن إن يا هل أو'), 'fa': W('در از به با که و را یا تا هر این آن'), 'hi': W('और या न मत एक यह वह कि तो'), 'ko': W('안 못 이 그 저 더 또 왜 내 네'),
}
PRON = {'ru': W('что как то я ты мы вы он'), 'uk': W('що як то я ти ми ви він')}
ENCL = {'ru': W('же бы ли ж б'), 'uk': W('же б би ж'), 'pl': W('się by'), 'hi': W('का की के को से में पर ने है हैं हूँ ही भी'), 'tr': W('mı mi mu mü da de')}

NOSTART = set('、。，．,.!?！？…‥・ー〜～：；:;）)］]｝}」』】〉》〕”’%％‰°々ゝゞヽヾぁぃぅぇぉっゃゅょゎゕゖァィゥェォッャュョヮヵヶㇰㇱㇲㇳㇴㇵㇶㇷㇸㇹㇺㇻㇼㇽㇾㇿ—―'); NOEND = set('（(［[｛{「『【〈《〔“‘￥$¥')
CJK = {'ja', 'zh', 'zh-hant'}; DENSE = CJK | {'th'}                                # языки без пробелов между словами
_bx = {}
def _need(name):
    """Маленький пакет ставится при первой надобности."""
    import importlib
    try: return importlib.import_module(name)
    except ImportError:
        import subprocess, sys; subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--break-system-packages', name], check=True, capture_output=True); importlib.invalidate_caches(); return importlib.import_module(name)
def _ends(s, lang):
    """Концы слов и фраз: BudouX (японский, китайский, тайский), для китайского ещё словарь jieba - граница там, где согласны оба. None - модулей нет."""
    if lang not in _bx:
        try: b = _need('budoux'); b = {'ja': b.load_default_japanese_parser, 'zh': b.load_default_simplified_chinese_parser, 'zh-hant': b.load_default_traditional_chinese_parser, 'th': b.load_default_thai_parser}[lang]().parse
        except Exception: b = None
        try: j = _need('rjieba').cut if lang.startswith('zh') else None
        except Exception: j = None
        _bx[lang] = [f for f in (b, j) if f]
    if not _bx[lang]: return None
    o = []
    for f in _bx[lang]:
        n = 0; e = set()
        for w in f(s): n += len(w); e.add(n)
        o.append(e)
    return set.intersection(*o)

_kind = lambda c: 'h' if '\u3041' <= c <= '\u309f' else 'k' if '\u30a0' <= c <= '\u30ff' else 'c' if c >= '\u3400' else ' '
def cuts(s, lang):
    """Где слово без пробелов можно рвать: {место: цена}. Мягкий перенос (U+00AD) и пробел нулевой ширины (U+200B) работают в любом языке."""
    out = {i+1: .15 for i, c in enumerate(s) if c == '\u200b'}; out.update({i+1: .9 for i, c in enumerate(s) if c == '\u00ad'})
    if lang not in DENSE or len(s) < 2: return out
    e = _ends(s, lang); good = e or set()
    for i in range(1, len(s)):
        a, b = s[i-1], s[i]
        if lang == 'th':
            if i in good and not ud.combining(b): out[i] = .1
            continue
        if b in NOSTART or a in NOEND or (a.isascii() and b.isascii()): continue
        k = _kind(a)+_kind(b); part = lang != 'ja' and b in '的了吗嗎吧呢啊呀着著地得'                # частица не начинает строку
        out[i] = .7*part if i in good or a in NOSTART and a not in 'ーっッ々' and k != 'hh' else .3+.7*part if e is None else 1.1 if k in ('hc', 'hk', 'ck', 'kc') else 2.2 if k in ('cc', 'kk') else 1.5
    return out

def upper(s, lang):
    if lang == 'tr' or lang == 'az': s = s.replace('i', 'İ')
    if lang == 'el': s = ''.join(c for c in ud.normalize('NFD', s) if c not in '\u0301\u0300\u0342\u0313\u0314')      # в заглавных ударения не ставят
    return ud.normalize('NFC', s.upper())

def norm(s, lang):
    """Неразрывные пробелы там, где их требует язык."""
    s = ud.normalize('NFC', s)
    if lang == 'fr': s = re.sub(r' ([!?:;»]+)', '\u00a0\\1', s).replace('« ', '«\u00a0')
    return s

rtl = lambda lang: SCRIPT.get(lang, 'latn') in ('arab', 'hebr')
# мерка: буква, по которой меряется кегль; её высота в заглавных оригинала; шаг строк в этих высотах (None - как в оригинале)
REF = {'kana': ('国', 1.28, 1.32), 'hani': ('国', 1.28, 1.32), 'hang': ('한', 1.28, 1.4), 'arab': ('H', 1.05, 1.95), 'hebr': ('ה', .92, 1.6), 'thai': ('ก', .84, 2.25), 'deva': ('क', .95, 1.9), 'laoo': ('ກ', .84, 2.25), 'khmr': ('ក', .84, 2.3), 'mymr': ('က', .8, 2.3)}
def ref(lang):
    k = SCRIPT.get(lang, 'latn'); return ('Н', 1., None) if k == 'cyrl' else ('H', 1., None) if k in ('latn', 'grek') else REF.get(k, ('H', 1., 1.9))
UPRIGHT = set(REF) | {'beng', 'guru', 'gujr', 'taml', 'telu', 'knda', 'mlym', 'sinh', 'ethi'}                    # наклон оригинала не переносится: курсива в этом письме нет
upright = lambda lang: SCRIPT.get(lang, 'latn') in UPRIGHT

def font(lang, w):
    """Шрифт по умолчанию: встроенный рукописный, а для других письмен - близкий к нему."""
    k = SCRIPT.get(lang, 'latn')
    if k in ('latn', 'cyrl'): return f'hand:{int(w)}'
    n = HAN[lang][0] if lang in HAN else S[k][2]; return f'{n}:{int(min(800, w*1.12))}'

def fonts(sc, lang):
    """Где искать букву, которой нет в выбранном шрифте."""
    if sc in ('hani', 'kana') and lang in HAN and not (sc == 'kana' and lang != 'ja'): return HAN[lang]
    return ('hand', 'noto-sans') if sc == 'latn' else tuple(x for x in S[sc][2:4] if x)
def subsets(sc): return LATIN if sc == 'latn' else S[sc][1]
