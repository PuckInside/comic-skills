"""docs/shape.gif: the balloon changes shape and the skill's own layout code refits the line on every frame: python examples/build_shape.py
Takes the finished an_h frame, paints the wall over its balloons and draws one moving balloon in the same ink."""
import os, sys
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '../plugins/comic-typeset/skills/comic-typeset/scripts'))
import core as T, balloon as U, layout as Y, lettering as X
T.LANG = 'ru'; LINE = 'ОЙ, Э-Э, ПО-МОЕМУ, ТУТ НЕ СКАЗАНО... ПОЖАЛУЙ, РЕШУ, ЧТО «ДА»?'
BG, W, PAD, SS, FPS = (21, 22, 27), 1000, 16, 2, 20; HOLD, MOVE = 1.15, .6                       # size and colours as in build_docs.py; seconds
#        centre x, y, half width, half height, squareness, wider at the bottom; in shares of the frame
KEYS = [(.755, .47, .185, .33, 2.1, 0), (.715, .36, .262, .185, 2.5, 0), (.770, .485, .125, .445, 2.4, 0), (.745, .46, .215, .36, 2.0, .38), (.735, .41, .232, .255, 4.5, 0)]

def plate(w):
    """The frame with bare wall where the balloons were."""
    im = np.array(Image.open(f'{HERE}/bitwam/an_h_ru.jpg').convert('RGB')); H, S = im.shape[:2]; n, l = cv2.connectedComponents((im.min(2) > 225).astype(np.uint8)); m = l == l[int(.3*H), int(.75*S)]; m = cv2.morphologyEx(np.pad(m, 60).astype(np.uint8), cv2.MORPH_CLOSE, U.EL(50))[60:-60, 60:-60]; m = cv2.dilate(m, U.EL(13)) > 0
    ring = (cv2.dilate(m.astype(np.uint8), U.EL(12)) > 0) & ~m & (im.min(2) > 90); wall = np.median(im[ring], 0); edge = 23; m[:edge] = m[-edge:] = m[:, -19:] = False; im[m] = wall
    return np.array(Image.fromarray(im).resize((w, round(H*w/S)), Image.LANCZOS))

def outline(k, w, h):
    """Contour of the balloon, slightly uneven like a hand-drawn one, without the tail and with it."""
    cx, cy, a, b, n, egg = k; t = np.linspace(0, 2*np.pi, 720, endpoint=False); c, s = np.cos(t), np.sin(t); r = 1+.006*np.sin(3*t+1)+.004*np.sin(5*t+2.2)+.0025*np.sin(9*t); y = np.sign(s)*np.abs(s)**(2/n)*r; x = np.sign(c)*np.abs(c)**(2/n)*r*(1+egg*y*.9)*(1-abs(egg)*.25)
    p = np.c_[(cx+x*a)*w, cy*h+y*b*h]; i = int(np.abs(t-np.deg2rad(158)).argmin()); u = p[i]; d = np.hypot(*(p-u).T); near = np.flatnonzero(d < .0165*w); q = p.copy(); tip = u+np.array((-.036, .012))*w; i0, i1 = near[0], near[-1]
    return p, np.vstack([q[:i0], tip, q[i1+1:]])

def bubble(p, w, h):
    m = np.zeros((h, w), np.uint8); cv2.fillPoly(m, [np.round(p).astype(np.int32)], 1); m = cv2.erode(m, U.EL(2)) > 0; B = U.Bubble(mask=m, wall=np.zeros_like(m), center=U._middle(m), cut=False, rect=False); B.dt = T._dt(m); B.ch = X._chords(m, B.center); return B

def build(out):
    w = (W-2*PAD)*SS; art = plate(w); h = art.shape[0]; F = X.Font('hand:440'); cap, lead = .031*w, 1.5; t = Y.Text(LINE, F); N = round((HOLD+MOVE)*FPS); A = []
    size = [Y.page([([LINE], bubble(outline(k, w, h)[0], w, h), F, 1.)], cap, lead, .8)[1] for k in KEYS]; print('letter size by shape:', *(f'{s:.0%}' for s in size))
    for i, k in enumerate(KEYS):
        q = KEYS[(i+1) % len(KEYS)]
        for f in range(N):
            v = max(0, (f+1-HOLD*FPS)/(MOVE*FPS)); e = v*v*(3-2*v)+.045*np.sin(np.pi*v)*np.sin(2*np.pi*(v-.5))*(v > .5); g = [a+(b-a)*e for a, b in zip(k, q)]; A.append((g, cap*(size[i]+(size[(i+1) % len(KEYS)]-size[i])*min(1, e))))
    seen = {}; own = {}
    def lay(g, c, text=t):                                                        # the layout of every frame comes from the skill
        key = (*np.round(g, 5), round(c, 3), id(text))
        if key not in seen:
            B = bubble(outline(g, w, h)[0], w, h); r = Y.fit(text, B, c, lead*c)
            while not r['ok'] and c > .7*cap: c *= .98; r = Y.fit(text, B, c, lead*c)
            o = []; n = len(r['lines'])
            for l, ws in enumerate(r['lines']):
                x = r['x']-F.width(X.line(ws))*c/2+X._hang(X.plain(ws), F, c)
                for z in range(len(ws)): a, b = F.width(X.line(ws[:z+1])), F.width(X.line(ws[z:z+1])); o.append((x+(a-b/2)*c, r['y']+(l-(n-1)/2)*r['lead']))
            seen[key] = np.array(o), c, ' / '.join(X.plain(v) for v in r['lines']), r['ok']
        return seen[key]
    P = [lay(*q) for q in A]; i = 0
    while i < len(P):                                                             # a line break that lives for under four frames only flickers: keep the previous one
        j = i
        while j < len(P) and P[j][2] == P[i][2]: j += 1
        if 0 < i and j-i < 4:
            s = P[i-1][2]; own.setdefault(s, Y.Text(s, F)); q = [lay(*A[n], own[s]) for n in range(i, j)]
            if all(v[3] for v in q) and all(abs(v[1]-P[n][1]) < .06*cap for v, n in zip(q, range(i, j))): P[i:j] = q
        i = j
    half = np.array([F.width(X.line([ws]))/2 for ws in t.words])
    for (g, _), (o, c, *_) in zip(A, P):                                           # no frame may have words over each other or outside the balloon
        d = np.abs(o[:, None]-o[None]); hit = (d[..., 0] < (half[:, None]+half[None])*c) & (d[..., 1] < c); np.fill_diagonal(hit, False); assert not hit.any(), ('words overlap', g); m = bubble(outline(g, w, h)[0], w, h).mask
        for (x, y), u in zip(o, half): assert all(m[int(y+j*c/2), int(x+i*u*c)] for i in (-1, 1) for j in (-1, 1)), ('word outside', g)
    for a, b in zip(P, P[1:]):
        if a[2] != b[2]: print('  ', b[2])
    frames = []; dur = []; last = None; corner = Image.new('L', (w, h), 0); ImageDraw.Draw(corner).rounded_rectangle((0, 0, w-1, h-1), 14*w/1145, fill=255); z = w/1145; font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', round(30*z))
    for (g, _), (pos, c, *_) in zip(A, P):
            state = (*np.round(g, 5), *np.round(pos, 2).ravel(), round(c, 2))
            if state == last: dur[-1] += 1000//FPS; continue
            last = state; im = art.copy(); q = np.round(outline(g, w, h)[1]*16).astype(np.int32); cv2.fillPoly(im, [q], (255,)*3, cv2.LINE_AA, 4); cv2.polylines(im, [q], True, (12, 12, 12), round(.0021*w), cv2.LINE_AA, 4); im[:round(.0157*h)] = art[:round(.0157*h)]
            for ws, (x, y) in zip(t.words, pos): X.draw(im, dict(cap=c, lead=lead*c, lines=[[ws]], x=x-X._hang(X.plain([ws]), F, c), y=y), F, ss=3)
            o = Image.new('RGB', (W*SS, h+2*PAD*SS), BG); o.paste(Image.fromarray(im), (PAD*SS,)*2, corner); d = ImageDraw.Draw(o); bx, by = PAD*SS, PAD*SS+h; d.rounded_rectangle((bx+12*z, by-68*z, bx+102*z, by-14*z), 12*z, fill=(255, 205, 75)); d.text((bx+57*z, by-41*z), 'RU', font=font, fill=(24, 24, 28), anchor='mm')
            frames.append(o.resize((W, o.height//SS), Image.LANCZOS)); dur.append(1000//FPS)
    pal = frames[0].quantize(128, Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE); Q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]; Q[0].save(out, save_all=True, append_images=Q[1:], duration=dur, loop=0, optimize=False, disposal=1); print(out, frames[0].size, len(Q), 'frames', sum(dur)/1000, 's', os.path.getsize(out)//1024, 'KB'); return frames

if __name__ == '__main__': build(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '../docs/shape.gif'))
