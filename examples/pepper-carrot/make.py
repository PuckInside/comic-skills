"""README sound effects: python examples/pepper-carrot/make.py [ru|ja|es]"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '../../plugins/comic-typeset/skills/comic-typeset/scripts'))
from page import run

OUT = os.path.join(HERE, 'out'); os.makedirs(OUT, exist_ok=True)
RED, BLUE, SAND, DEEP = '#f44248', '@1020,920', '#face96', '#2e7eac'
PLACES = [                                                                       # which word, line along the letter tops, line along the bottoms, colour
    ('gulp', [(459, 998), (533, 996)], [(459, 1034), (531, 1036)], RED), ('gulp', [(482, 1056), (540, 1054)], [(482, 1083), (537, 1082)], RED),
    ('gulp', [(1016, 905), (1080, 915)], [(1016, 937), (1078, 944)], BLUE), ('gulp', [(1017, 957), (1080, 965)], [(1018, 987), (1076, 994)], BLUE),
    ('gulp', [(1240, 898), (1326, 888)], [(1242, 940), (1322, 932)], SAND), ('gulp', [(1265, 962), (1326, 958)], [(1266, 990), (1324, 985)], SAND),
    ('spit', [(430, 1892), (490, 1880), (546, 1868)], [(440, 1970), (490, 1930), (550, 1896)], RED),
    ('splat', [(912, 2030), (980, 2038), (1050, 2022)], [(914, 2060), (980, 2070), (1055, 2050)], DEEP),
    ('mmm', [(1252, 1622), (1340, 1636)], [(1254, 1660), (1340, 1657)], SAND)]
WORDS = {'ru': dict(gulp='Глык', spit='Тьфуу!', splat='Сссплюх', mmm='Ммм'), 'ja': dict(gulp='ゴクッ', spit='ブーッ！', splat='ベチャッ', mmm='んー'), 'es': dict(gulp='Glup', spit='¡Pfff!', splat='Splash', mmm='Mmm')}

if __name__ == '__main__':
    for lang, words in WORDS.items():
        if sys.argv[1:] and lang not in sys.argv[1:]: continue
        run(os.path.join(HERE, 'page_original.jpg'), out=os.path.join(OUT, 'page'), lang=lang, sound=dict(rough=.5, cut=.012, **({} if lang == 'ja' else dict(font='hand:700'))),
            sfx=[dict(text=words[w], top=top, bottom=bottom, color=color) for w, top, bottom, color in PLACES])
