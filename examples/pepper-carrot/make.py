"""README sound effects: python examples/pepper-carrot/make.py [ru|ja|es]"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '../../plugins/comic-typeset/skills/comic-typeset/scripts'))
from page import run

OUT = os.path.join(HERE, 'out'); os.makedirs(OUT, exist_ok=True)
RED, BLUE, SAND, DEEP = (244, 66, 72), (148, 194, 236), (250, 206, 150), (46, 126, 172)

def sound(text, orig, area, color, **more):
    return dict(text=text, orig=orig, style='hand', dry=-1, area=area, color=color, **more)

WORDS = {'ru': ('ГЛЫК', 'ТЬФУУ!', 'СССПЛЮХ', 'МММ'), 'ja': ('ゴクッ', 'ブーッ！', 'ベチャッ', 'んー'), 'es': ('GLUP', '¡PFFF!', 'SPLASH', 'MMM')}

for lang, (gulp, spit, splat, mmm) in WORDS.items():
    if sys.argv[1:] and lang not in sys.argv[1:]: continue
    run(os.path.join(HERE, 'page_original.jpg'), out=os.path.join(OUT, 'page'), lang=lang, noise=None, draw=True, sfx=[
        sound(gulp, 'Gulp', (452, 990, 541, 1047), RED), sound(gulp, 'Gulp', (476, 1047, 547, 1090), RED, seed=3),
        sound(gulp, 'Gulp', (1010, 900, 1088, 952), BLUE), sound(gulp, 'Gulp', (1012, 953, 1086, 1000), BLUE, seed=3),
        sound(gulp, 'Gulp', (1235, 884, 1332, 946), SAND), sound(gulp, 'Gulp', (1260, 947, 1334, 994), SAND, seed=3),
        sound(spit, 'Splurp!', [(429, 1884), (490, 1884), (536, 1864), (554, 1864), (554, 1904), (535, 1924), (478, 1944), (478, 1978), (430, 1978)], RED, inpaint=True),
        sound(splat, 'sssplat', (908, 2022, 1060, 2080), DEEP),
        sound(mmm, 'Mmm', (1248, 1620, 1346, 1664), SAND)])
