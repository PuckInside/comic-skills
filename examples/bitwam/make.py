"""README examples. Everything: python examples/bitwam/make.py; one language: python examples/bitwam/make.py ja"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '../../plugins/comic-typeset/skills/comic-typeset/scripts'))
from page import run

OUT = os.path.join(HERE, 'out'); os.makedirs(OUT, exist_ok=True)
PAGES = {
    'am': [('СУС.', (870, 225)),
           ('...А ТАК... ...МОЖНО?', (1000, 550)),
           ('ДА БЕЗ ПРОБЛЕМ, РАДЫ ТЕБЯ ВИДЕТЬ. ПРИСАЖИВАЙСЯ.', (1106, 1290))],
    'an': [('А РАЗВЕ ЭТО НЕ НАРУШАЕТ ЗАКОН СОХРАНЕНИЯ ЭНЕРГИИ?', (1105, 160)),
           ('ОЙ... ЛАДНО, ТОГДА ЗАБУДЬ... ...СТОЙ', (1000, 785))],
    'am_b': [('ЭМ, НЕ НАДО, ПОЖАЛУЙСТА... ...ЗА ПЛЕЧО... ПРОСТИ', (600, 150)),
             ('ОЙ, НЕТ, ЭТО *ТЫ* ПРОСТИ, Я ЗАБЫЛА!', (1620, 860)),
             ('ИЗВИНЯТЬСЯ НАДО МНЕ.', (700, 1290))],
    'an_h': [('ОЙ, Э-Э, ПО-МОЕМУ, ТУТ НЕ СКАЗАНО...', (1660, 267)),
             ('...ПОЖАЛУЙ, РЕШУ, ЧТО «ДА»?', (1700, 900))],
    'ai': [('С ВАМИ САКУ, И МЫ СНОВА ИГРАЕМ В «УЛИЦУ», А ТОЧНЕЕ, ПРОХОДИМ ЕЁ ЗА БОМЖА!', (460, 320))],
    'al': [(['ЭМ, ПРИВЕТ! ТЫ НА НАСТОЛКИ?', 'ЭМ, ПРИВЕТ! ПРИШЁЛ НА НАСТОЛКИ?'], (590, 390))],
}
AM = ((870, 225), (1000, 550), (1106, 1290))
LANGS = {                                                                        # one frame, eight languages
    'es': ['RARO.', '...¿ESTO... ...ESTÁ BIEN?', 'SÍ, SIN PROBLEMA, QUÉ BUENO QUE ESTÉS AQUÍ. SIÉNTATE.'],
    'fr': ['LOUCHE.', '...ÇA... ...VOUS VA ?', 'OUAIS, PAS DE SOUCI, ÇA FAIT PLAISIR DE T\'AVOIR. ASSIEDS-TOI.'],
    'de': ['SUS.', '...IST DAS... ...OKAY?', 'JO, KEIN DING, SCHÖN, DASS DU DA BIST. SETZ DICH.'],
    'zh': ['可疑。', '……这样……可以吗？', '当然没问题，你能来真好。快坐吧。'],
    'ja': ['怪しい', '……それって……いいの？', 'うん、全然いいよ！来てくれてうれしいな！さ、座って！'],
    'ko': ['수상해.', '...그래도... ...괜찮아?', '그럼, 문제없지. 와 줘서 반가워. 앉아.'],
    'ar': ['مريب.', '...هل هذا... ...مناسب؟', 'أجل، لا مشكلة، سعداء بوجودك معنا. المقعد لك.'],
}
SHORT = {                                                                        # scripts with their own layout rules
    'ja': ('あの、こんにちは！テーブルゲームしに来たの？', dict(vertical=True)),
    'hi': ('अरे, नमस्ते! बोर्ड गेम खेलने आए हो?', {}),
    'th': ('เอ่อ สวัสดี! มาเล่นบอร์ดเกมเหรอ?', {}),
    'uk': ('ЕМ, ПРИВІТ! ТИ НА НАСТІЛКИ?', {}),
}
page = lambda n: os.path.join(HERE, f'{n}_original.png')
if __name__ == '__main__':
    pick = sys.argv[1:]
    for name, text in PAGES.items():
        if not pick or name in pick or 'ru' in pick: run(page(name), out=os.path.join(OUT, name), text=text, lang='ru')
    for lang, lines in LANGS.items():
        if not pick or lang in pick: run(page('am'), out=os.path.join(OUT, 'am'), text=list(zip(lines, AM)), lang=lang)
    for lang, (line, more) in SHORT.items():
        if not pick or lang in pick: run(page('al'), out=os.path.join(OUT, 'al'), text=[(line, (590, 390))], lang=lang, **more)
