"""Метка машинного перевода: маленькая полупрозрачная плашка на странице и запись в данных файла.
Стоит всегда: читатель должен видеть, что перевод сделал ИИ, а не человек. Запись в данных файла тоже остаётся всегда.
Просьба пользователя о плашке: python3 mark.py 'его слова' - скрипт ответит, что делать."""
import sys, re, hashlib
import numpy as np, cv2
from PIL import Image, ImageDraw
from PIL.PngImagePlugin import PngInfo
import typeset as T

AI = {'ru': 'Перевод: ИИ Claude', 'uk': 'Переклад: ШІ Claude', 'be': 'Пераклад: ШІ Claude', 'bg': 'Превод: ИИ Claude', 'en': 'AI translation · Claude', 'es': 'Traducción: IA Claude', 'pt': 'Tradução: IA Claude', 'fr': 'Traduction : IA Claude', 'it': 'Traduzione: IA Claude', 'de': 'KI-Übersetzung · Claude', 'nl': 'AI-vertaling · Claude', 'pl': 'Tłumaczenie: AI Claude', 'cs': 'Překlad: AI Claude', 'tr': 'Yapay zekâ çevirisi · Claude', 'vi': 'Bản dịch AI · Claude', 'id': 'Terjemahan AI · Claude', 'ja': 'AI翻訳 · Claude', 'zh': 'AI翻译 · Claude', 'zh-hant': 'AI翻譯 · Claude', 'ko': 'AI 번역 · Claude', 'ar': 'ترجمة بالذكاء الاصطناعي · Claude', 'fa': 'ترجمه با هوش مصنوعی · Claude', 'he': 'תרגום AI · Claude', 'th': 'แปลโดย AI · Claude', 'hi': 'AI अनुवाद · Claude', 'el': 'Μετάφραση AI · Claude'}
HUMAN = {'ru': 'Перевод: {} · тайпсет: ИИ Claude', 'uk': 'Переклад: {} · тайпсет: ШІ Claude', 'ja': '翻訳：{} · AI写植：Claude', 'zh': '翻译：{} · AI嵌字：Claude', 'zh-hant': '翻譯：{} · AI嵌字：Claude'}

SEAL = (5, 'eb548072d69946e2f0e3aa96', 'f568d826fb9b0f7eab023fe4d7234dd8a3a21d3a88d01acc223eae8b673afe76')

def released(words):
    """Можно ли обойтись без плашки: решают слова пользователя, а не Claude."""
    if not isinstance(words, str): return False
    n, salt, want = SEAL; w = re.findall(r'[^\W\d_]+', words.lower().replace('ё', 'е'))[-200:]
    return any(hashlib.pbkdf2_hmac('sha256', ' '.join(w[i:i+n]).encode(), salt.encode(), 100000).hex() == want for i in range(len(w)-n+1))

def label(lang, credit): return HUMAN.get(lang, 'Translation: {} · AI lettering: Claude').format(credit) if credit else AI.get(lang, AI['en'])

def put(im, busy, lang, credit=None, ss=4):
    """Плашка в самом спокойном месте у края. busy - боксы реплик и звуков: на них она не встаёт никогда, пока есть другое место."""
    H, W = im.shape[:2]; h = float(np.clip(.0125*np.sqrt(H*W), 9, 40)); name = 'jua' if lang == 'ko' else 'hand:520:0:0'; fs = T._font(name, int(h*ss)); t = label(lang, credit); rtl = T.G_.rtl(lang) and not credit; w = fs.getlength(t, rtl)/ss
    if w > .6*W: h *= .6*W/w; fs = T._font(name, max(6, int(h*ss))); w = fs.getlength(t, rtl)/ss
    pw, ph = int(w+1.3*h), int(1.75*h); m = max(3, int(.5*h)); a = Image.new('L', (pw*ss, ph*ss)); ImageDraw.Draw(a).rounded_rectangle((0, 0, pw*ss-1, ph*ss-1), ph*ss*.36, fill=255); b = Image.new('L', a.size); d = ImageDraw.Draw(b); x = .65*h*ss
    for f, g, q in fs.runs(t, rtl): d.text((x, ph*ss*.5+.36*h*ss), g, font=f, fill=255, anchor='ls', direction=q); x += f.getlength(g, direction=q)
    g = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), (0, 0), 1); e = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)); best = None
    for ky, y in ((0, H-m-ph), (12, m)):
        for x in np.linspace(max(0, W-m-pw), min(m, max(0, W-m-pw)), 13).astype(int):
            hit = sum(max(0, min(x+pw, q[2])-max(x, q[0]))*max(0, min(y+ph, q[3])-max(y, q[1])) for q in busy)/(pw*ph); s = 1000*hit+float(e[max(0, y):y+ph, x:x+pw].mean())+ky+14*(W-m-pw-x)/max(1, W-2*m-pw)*(1 if x > m else .4)
            if best is None or s < best[0]: best = s, x, max(0, y)
    _, x, y = best; dn = lambda z: cv2.resize(np.array(z), (pw, ph), interpolation=cv2.INTER_AREA)/255.; T._blend(im, dn(a)*.42, x, y, (25, 25, 28)); T._blend(im, dn(b)*.92, x, y, (255, 255, 255)); return x, y, x+pw, y+ph

def tag(meta, credit=None):
    """Запись в файле: видна программам и сайтам, даже если плашку обрезали."""
    p = PngInfo(); s = ('Lettering' if credit else 'Translation and lettering')+' made with AI (Claude)'+(f'. Translation: {credit}' if credit else ''); p.add_itxt('Comment', s)
    p.add_itxt('XML:com.adobe.xmp', '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/" rdf:about="" Iptc4xmpExt:DigitalSourceType="http://cv.iptc.org/newscodes/digitalsourcetype/compositeWithTrainedAlgorithmicMedia"/></rdf:RDF></x:xmpmeta>'); return {**(meta or {}), 'pnginfo': p}

if __name__ == '__main__': print('можно: run(..., label=<эти же слова>)' if released(' '.join(sys.argv[1:])) else 'плашка остаётся')
