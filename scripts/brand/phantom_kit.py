"""The Phantom Sensor logo (the circle with the orbit eye in it) in every version we need.

    python -B scripts/brand/phantom_kit.py      # writes docs/brand/phantom_sensor/final/

logo_dark / logo_transparent / logo_white: circle and name.  emblem_*: the circle alone.  icon_*: simplified for small sizes.
"""
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from phantom_logo import png, OUT
from phantom_eye import *
from phantom_circle import mark

F = OUT / 'final'; S = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="{}">'; EM = '190 10 1220 1220'
PAPER = {CYAN: '#19c9b8', BLUE: '#2f8fe6', PINK: '#e44fd2', WHITE: '#0d0d1e'}


def paper_words():
    s = lettering()
    for a, b in PAPER.items(): s = s.replace(a, b)
    return s


def small(tiny=False):
    """Few, thick shapes: the circle, two crossed rings inside it and a large Wi-Fi pupil. The tiny one (tab size) keeps only the circle and the pupil."""
    o = f'<rect x="12" y="12" width="1000" height="1000" rx="220" fill="{VOID}"/>'; P = Plane(512, 512)
    g = f'<defs><linearGradient id="sa" gradientUnits="userSpaceOnUse" x1="90" y1="800" x2="930" y2="300"><stop offset="0" stop-color="{CYAN}"/><stop offset=".45" stop-color="{BLUE}"/><stop offset="1" stop-color="{PINK}"/></linearGradient><linearGradient id="sb" gradientUnits="userSpaceOnUse" x1="90" y1="300" x2="930" y2="800"><stop offset="0" stop-color="{PINK}"/><stop offset=".55" stop-color="{DEEP}"/><stop offset="1" stop-color="{BLUE}"/></linearGradient></defs>'
    if tiny: return S.format('0 0 1024 1024') + o + band(P, 372, 440, 137, 403, CYAN) + band(P, 372, 440, 53, 127, PINK) + wifi(512, 672, 330, w=.23) + '</svg>'
    rim = ''.join(band(P, 408, 452, a, b, 'url(#sa)') for a, b in ((-62, 18), (26, 62), (70, 172), (180, 214), (222, 290))); front = ''
    for rot, c in ((-22, 'url(#sa)'), (22, 'url(#sb)')):
        Q = Plane(512, 520, 58, rot, .0005); front += band(Q, 262, 366, 184, 356, VOID) + band(Q, 284, 346, 184, 356, c)
    eye = f'<circle cx="512" cy="496" r="212" fill="{VOID}"/>' + band(Plane(512, 496), 172, 200, 0, 359.99, CYAN) + wifi(512, 566, 150, w=.22)
    return S.format('0 0 1024 1024') + g + o + rim + eye + front + '</svg>'


if __name__ == '__main__':
    F.mkdir(parents=True, exist_ok=True); eye, name = f'<g filter="url(#glow)">{mark()}</g>', f'<g filter="url(#soft)" transform="translate(0 20)">{lettering()}</g>'; full_ = '0 0 1600 1600'
    J = {'logo_dark': (full_, DEFS + '<rect width="1600" height="1600" fill="url(#bg)"/>' + eye + name, 2000, 2000), 'logo_transparent': (full_, DEFS + eye + name, 2000, 2000), 'logo_white': (full_, DEFS + '<rect width="1600" height="1600" fill="#fff"/>' + mark() + '<g transform="translate(0 20)">' + paper_words() + '</g>', 2000, 2000),
         'emblem_transparent': (EM, DEFS + eye, 2000, 2000), 'emblem_for_white': (EM, DEFS + mark(), 2000, 2000)}
    def go(k): v, b, w, h = J[k]; s = S.format(v) + b + '</svg>'; (F / f'{k}.svg').write_text(s, encoding='utf8'); png(s, F / f'{k}.png', w, h)
    with ThreadPoolExecutor(3) as ex: list(ex.map(go, J))
    for n, t in (('icon', False), ('icon_tiny', True)): s = small(t); (F / f'{n}.svg').write_text(s, encoding='utf8'); png(s, F / f'{n}_1024.png', 1024, 1024)
    a, b = (Image.open(F / f'{n}_1024.png').convert('RGBA') for n in ('icon', 'icon_tiny')); z = lambda q: (b if q <= 32 else a).resize((q, q), Image.LANCZOS)
    for q in (512, 192, 64, 32): z(q).save(F / f'icon_{q}.png')
    q = (256, 128, 64, 48, 32, 24, 16); z(256).save(F / 'icon.ico', sizes=[(v, v) for v in q], append_images=[z(v) for v in q[1:]]); print(*sorted(p.name for p in F.iterdir()))
