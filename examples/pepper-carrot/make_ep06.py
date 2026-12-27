"""README full pages, Pepper&Carrot episode 6: python examples/pepper-carrot/make_ep06.py [07|08]"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '../../plugins/comic-typeset/skills/comic-typeset/scripts'))
from page import run

OUT = os.path.join(HERE, 'out'); os.makedirs(OUT, exist_ok=True)

def sound(text, orig, area): return dict(text=text, orig=orig, area=area, color='white', outline=[('black', 4)], inpaint=True)

PAGES = {
    '07': dict(text=[
        ('...Ого, круто!', (109, 1269), dict(center=(108, 1266))),
        ('Так теперь моя очередь?', (168, 1308), dict(center=(172, 1312))),
        ('...Над моим зельем хоть посмеются, потому что...', (168, 1422)),
        ('Беги, дурёха!', (941, 1265)),
        ('Конкурс окончен! ...Спасайся!', (946, 1469)),
    ], sfx=[
        sound('КАР-КАР-КААААААР', 'CAW-CAW-Caaaaaaaawww', [(64, 423), (102, 339), (615, 70), (653, 83), (647, 130), (410, 258), (95, 482)]),
        sound('БАМ!', 'BAM!', [(698, 1025), (717, 916), (897, 888), (930, 897), (897, 995), (717, 1033)]),
    ]),
    '08': dict(text=[
        ('Ну вот...', (277, 201)),
        ('...как обычно, все уходят, когда наша очередь', (303, 275)),
        ('Зато теперь я знаю, на что сгодится твоё «зелье», Кэррот', (801, 402)),
        ('...приберём тут всё и пойдём домой!', (859, 526)),
        ('ЭЙ!', (160, 770)),
        ('Ты,/*зомби-канарейка-переросток!*', (517, 785)),
        ('Хочешь попробовать последнее зелье?..', (239, 1262)),
        ('...не особо, да?', (898, 1427)),
    ], sfx=[
        sound('ТРЕСЬ!', 'CRACK!', [(873, 1083), (870, 986), (898, 958), (1027, 929), (1037, 999), (963, 1044), (898, 1086)]),
    ]),
}

for n, page in PAGES.items():
    if sys.argv[1:] and n not in sys.argv[1:]: continue
    run(os.path.join(HERE, f'ep06_p{n}_original.jpg'), out=os.path.join(OUT, f'ep06_p{n}'), lang='ru', noise=None, draw=True, **page)
