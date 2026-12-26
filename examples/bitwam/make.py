"""Примеры из README: python examples/bitwam/make.py"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '../../plugins/comic-typeset-ru/skills/comic-typeset-ru/scripts'))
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
    'al': [('ЭМ, ПРИВЕТ! ТЫ К НАМ НА НАСТОЛКИ?', (590, 390))],
}
for name, text in PAGES.items():
    run(os.path.join(HERE, f'{name}_original.png'), out=os.path.join(OUT, name), text=text)
