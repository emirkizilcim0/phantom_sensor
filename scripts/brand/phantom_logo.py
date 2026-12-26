"""Draw the Phantom Sensor logo proposals as vector files (SVG) and pictures (PNG).

    python -B scripts/brand/phantom_logo.py        # writes docs/brand/phantom_sensor/

Everything is drawn from plain geometry; the lettering is turned into outlines, so the SVGs need no font.
"""
import math, subprocess, sys, tempfile
from pathlib import Path

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

OUT = Path(__file__).resolve().parents[2] / 'docs/brand/phantom_sensor'; EDGE = 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe'
CYAN, BLUE, PINK, DEEP, NIGHT, WHITE = '#7dfff0', '#6cc4ff', '#ff7ef0', '#b93c96', '#0d0d1e', '#f4f4fc'
ON_WHITE = {CYAN: '#19c9b8', BLUE: '#2f8fe6', PINK: '#e44fd2'}      # the same hues, deep enough to read on paper
FONT = instantiateVariableFont(TTFont('C:/Windows/Fonts/bahnschrift.ttf'), {'wght': 600, 'wdth': 100})


def words(s, x, y, size, fill, track=0., mid=True):
    g, cm, k = FONT.getGlyphSet(), FONT.getBestCmap(), size / FONT['head'].unitsPerEm; w = sum(g[cm[ord(c)]].width * k + track for c in s) - track; x -= w / 2 if mid else 0; o = []
    for c in s:
        p = SVGPathPen(g); g[cm[ord(c)]].draw(p); o.append(f'<path transform="translate({x:.2f} {y:.2f}) scale({k:.5f} {-k:.5f})" d="{p.getCommands()}"/>'); x += g[cm[ord(c)]].width * k + track
    return f'<g fill="{fill}">{"".join(o)}</g>', w


def arc(cx, cy, r, a, b, w, col, op=1., cap='round'):
    """Stroke from angle a to b in degrees; 0 is right, 90 is up."""
    P = lambda t: (cx + r * math.cos(math.radians(t)), cy - r * math.sin(math.radians(t))); (x0, y0), (x1, y1) = P(a), P(b)
    return f'<path d="M{x0:.2f} {y0:.2f}A{r} {r} 0 {int(abs(b - a) > 180)} {int(b < a)} {x1:.2f} {y1:.2f}" fill="none" stroke="{col}" stroke-width="{w}" stroke-linecap="{cap}" opacity="{op}"/>'


dot = lambda x, y, r, c, op=1.: f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}" opacity="{op}"/>'
GRAD = lambda i: f'<defs><linearGradient id="g{i}" gradientUnits="userSpaceOnUse" x1="70" y1="330" x2="330" y2="70"><stop offset="0" stop-color="{CYAN}"/><stop offset=".42" stop-color="{BLUE}"/><stop offset="1" stop-color="{PINK}"/></linearGradient></defs>'


def presence(bg):
    """The dot of the Wi-Fi icon is a head: somebody is there."""
    me = WHITE if bg == NIGHT else DEEP
    return GRAD('a') + arc(200, 200, 168, -50, 230, 17, 'url(#ga)') + ''.join(arc(200, 232, r, 45, 135, 18, c) for r, c in ((50, CYAN), (87, BLUE), (124, PINK))) + dot(200, 232, 22, me) + arc(200, 336, 62, 18, 162, 18, me)


def echo(bg):
    """A ring and its fainter twin: the thing you cannot see, sensed by Wi-Fi."""
    return GRAD('b') + arc(226, 200, 146, -76, 76, 10, PINK) + arc(178, 200, 146, 0, 359.99, 17, 'url(#gb)', cap='butt') + ''.join(arc(178, 254, r, 45, 135, 18, c) for r, c in ((46, CYAN), (83, BLUE), (120, PINK))) + dot(178, 254, 17, CYAN)


MARKS = {'A_presence': presence, 'B_echo': echo}


def lockup(m, bg):
    a, _ = words('PHANTOM', 400, 610, 104, WHITE if bg == NIGHT else NIGHT, 14); b, _ = words('SENSOR', 400, 684, 46, PINK if bg == NIGHT else DEEP, 34)
    k = m(bg)
    for c, d in ON_WHITE.items(): k = k if bg == NIGHT else k.replace(c, d)
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 800"><rect width="800" height="800" fill="{bg}"/><g transform="translate(190 60) scale(1.05)">{k}</g>{a}{b}</svg>'


def png(svg, path, w, h):
    with tempfile.TemporaryDirectory() as t:
        p = Path(t, 'a.html'); p.write_text(f'<body style="margin:0;background:transparent"><style>svg{{display:block;width:{w}px;height:{h}px}}</style>{svg}</body>', encoding='utf8')
        subprocess.run([EDGE, '--headless', '--disable-gpu', '--hide-scrollbars', '--no-first-run', f'--user-data-dir={t}/u', '--default-background-color=00000000', f'--window-size={w},{h}', f'--screenshot={path}', p.as_uri()], capture_output=True, timeout=60)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    for n, m in MARKS.items():
        
        for t, bg in (('', NIGHT), ('_on_white', '#ffffff')): s = lockup(m, bg); (OUT / f'{n}{t}.svg').write_text(s, encoding='utf8'); png(s, OUT / f'{n}{t}.png', 1200, 1200)
    g = ''
    for i, (n, m) in enumerate(MARKS.items()):
        for j, bg in enumerate((NIGHT, '#ffffff')):
            q = lockup(m, bg).replace('<svg ', f'<svg x="{i * 800}" y="{j * 800}" width="800" height="800" ', 1).replace('id="g', f'id="g{j}').replace('url(#g', f'url(#g{j}').replace('mw"', f'mw{j}"').replace('#mw)', f'#mw{j})'); g += q
        for k, z in enumerate((128, 64, 32)): g += f'<rect x="{i * 800 + 180 + k * 170}" y="1640" width="150" height="150" fill="none"/><svg x="{i * 800 + 200 + k * 170}" y="{1720 - z / 2}" width="{z}" height="{z}" viewBox="0 0 400 400">{m(NIGHT).replace("#g", "#g0").replace("#mw", "#mw0")}</svg>'
    for i, c in enumerate('AB'): g += words(c, i * 800 + 60, 100, 64, '#8da4be', mid=False)[0]
    png(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 1840"><rect width="1600" height="1840" fill="{NIGHT}"/>{g}</svg>', OUT / 'compare.png', 1400, 1610); print(*sorted(p.name for p in OUT.iterdir()))
