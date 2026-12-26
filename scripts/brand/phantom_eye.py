"""Phantom Sensor eye logos: neon rings, ellipses and a Wi-Fi pupil. Every shape and letter is drawn here from geometry.

    python -B scripts/brand/phantom_eye.py [orbit lens ghost]     # writes docs/brand/phantom_sensor/eye_*.svg / .png
"""
import math, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from phantom_logo import png, OUT

CYAN, BLUE, PINK, DEEP, VOID, WHITE = '#7dfff0', '#6cc4ff', '#ff7ef0', '#b93c96', '#0d0d1e', '#f4f4fc'
rad = np.radians


def poly(p, fill, op=1., extra=''): return f'<path d="M{"L".join(f"{x:.1f} {y:.1f}" for x, y in p)}Z" fill="{fill}" opacity="{op}" {extra}/>'
def line(p, col, w, op=1., extra=''): return f'<path d="M{"L".join(f"{x:.1f} {y:.1f}" for x, y in p)}" fill="none" stroke="{col}" stroke-width="{w}" opacity="{op}" {extra}/>'


class Plane:
    """A flat ring seen in space: tilted by `tilt` (0 = facing us), then turned by `rot` on the page."""
    def __init__(s, cx, cy, tilt=0., rot=0., per=0.): s.c, s.t, s.r, s.p = (cx, cy), rad(tilt), rad(rot), per
    def __call__(s, r, a):
        r, a = np.broadcast_arrays(np.asarray(r, float), rad(np.asarray(a, float))); x, y0 = r * np.cos(a), r * np.sin(a); y, z = y0 * np.cos(s.t), y0 * np.sin(s.t); k = 1 / (1 + s.p * z); x, y = x * k, y * k
        return np.stack([s.c[0] + x * np.cos(s.r) + y * np.sin(s.r), s.c[1] + x * np.sin(s.r) - y * np.cos(s.r)], -1)


def band(P, r0, r1, a, b, col, op=1., cut=0.):
    """Ring segment from angle a to b; cut slants its two ends."""
    n = max(3, int(abs(b - a) / 1.5)); return poly(np.concatenate([P(r1, np.linspace(a + cut, b - cut, n)), P(r0, np.linspace(b, a, n))]), col, op)


def segs(P, r0, r1, spans, col, op=1., cut=0.): return ''.join(band(P, r0, r1, a, b, col, op, cut) for a, b in spans)
def dots(P, r0, r1, n, col, op=1., duty=.5, a=0., b=360.): s = (b - a) / n; return ''.join(band(P, r0, r1, a + i * s, a + (i + duty) * s, col, op) for i in range(n))


def wifi(cx, cy, k, cols=(CYAN, BLUE, PINK), w=.17):
    P = Plane(cx, cy); o = f'<circle cx="{cx}" cy="{cy}" r="{k * .15:.1f}" fill="{cols[0]}"/>'
    for r, c in zip((.40, .72, 1.04), cols): o += band(P, k * (r - w / 2), k * (r + w / 2), 47, 133, c, cut=-3)
    return o


def spectrum(cx, cy, r0, h, n=52, seed=3, squash=1.):
    """The iris fibres are the 52 radio channels the receiver listens to."""
    g = np.random.default_rng(seed); q = np.arange(n); v = .45 + .28 * np.sin(q * .55 + 1) + .20 * np.sin(q * 1.27) + .12 * g.random(n); P = Plane(cx, cy); o = ''
    for i in q:
        a = 90 + (i + .5) * 360 / n; m = i / n; c = CYAN if m < .2 or m > .8 else BLUE if m < .36 or m > .64 else PINK; o += band(P, r0, r0 + h * float(np.clip(v[i], .15, 1)), a - 2.1, a + 2.1, c, .95)
    return o


from phantom_letters import G                                               # own angular alphabet


def word(s, cx, y, k, w, col, gap=2.2, op=1.):
    W = sum((5 if c == 'M' else 4) + gap for c in s) - gap; x = cx - W * k / 2; o = ''
    for c in s: o += ''.join(line([(x + a * k, y + b * k) for a, b in p], col, w, op, 'stroke-linejoin="miter" stroke-miterlimit="6"') for p in G[c]); x += ((5 if c == 'M' else 4) + gap) * k
    return o, W * k


def lettering(y=1240):
    """PHANTOM with a clean scanning cut through it, over a slim SENSOR."""
    k, t = 25, 18; p, w = word('PHANTOM', 800, y, k, t, WHITE, 2.7); s, ws = word('SENSOR', 800, y + 212, 10.5, 8, PINK, 6.4); a, b = y + 98, y + 106
    cut = f'<clipPath id="lo"><rect x="0" y="{y - 40}" width="1600" height="{a - y + 40}"/><rect x="0" y="{b}" width="1600" height="100"/></clipPath><clipPath id="lm"><rect x="0" y="{b}" width="1600" height="18"/></clipPath>'
    g = word('PHANTOM', 792, y, k, t, CYAN, 2.7)[0] + word('PHANTOM', 808, y, k, t, PINK, 2.7)[0]
    return f'{cut}<g clip-path="url(#lo)">{p}</g><g clip-path="url(#lm)">{g}{word("PHANTOM", 800, y, k, t, WHITE, 2.7)[0]}</g>' + s + ''.join(line([(800 + d * (ws / 2 + 45), y + 244), (800 + d * (w / 2), y + 244)], BLUE, 3, .7) + poly([(800 + d * (w / 2), y + 236), (800 + d * (w / 2 - 44), y + 236), (800 + d * (w / 2 - 52), y + 244), (800 + d * (w / 2), y + 244)], CYAN) for d in (-1, 1))


DEFS = f'''<defs><radialGradient id="bg" gradientUnits="userSpaceOnUse" cx="800" cy="620" r="900"><stop offset="0" stop-color="#1b1a3c"/><stop offset=".55" stop-color="#101026"/><stop offset="1" stop-color="{VOID}"/></radialGradient>
<linearGradient id="lid" gradientUnits="userSpaceOnUse" x1="150" y1="800" x2="1450" y2="430"><stop offset="0" stop-color="{CYAN}"/><stop offset=".45" stop-color="{BLUE}"/><stop offset="1" stop-color="{PINK}"/></linearGradient><linearGradient id="dil" gradientUnits="userSpaceOnUse" x1="150" y1="430" x2="1450" y2="800"><stop offset="0" stop-color="{PINK}"/><stop offset=".55" stop-color="{DEEP}"/><stop offset="1" stop-color="{BLUE}"/></linearGradient>
<radialGradient id="core" gradientUnits="userSpaceOnUse" cx="800" cy="620" r="190"><stop offset="0" stop-color="#1d3a5c"/><stop offset=".7" stop-color="#0c1428"/><stop offset="1" stop-color="#090b18"/></radialGradient>
<filter id="glow" x="-20%" y="-20%" width="140%" height="140%"><feGaussianBlur stdDeviation="22" result="a"/><feGaussianBlur in="SourceGraphic" stdDeviation="6" result="b"/><feComponentTransfer in="a" result="c"><feFuncA type="linear" slope=".75"/></feComponentTransfer><feMerge><feMergeNode in="c"/><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter><filter id="soft" x="-10%" y="-30%" width="120%" height="160%"><feGaussianBlur stdDeviation="16" result="a"/><feComponentTransfer in="a" result="c"><feFuncA type="linear" slope=".45"/></feComponentTransfer><feMerge><feMergeNode in="c"/><feMergeNode in="SourceGraphic"/></feMerge></filter></defs>'''


def iris(R=250):
    """Round iris: thin scale, spectrum fibres, a broken ring, and the Wi-Fi pupil."""
    P = Plane(800, 620); k = R / 250
    return f'<circle cx="800" cy="620" r="{R * 1.02}" fill="{VOID}"/>' + dots(P, 238 * k, 250 * k, 120, BLUE, .8, .4) + segs(P, 216 * k, 229 * k, [(20, 118), (128, 160), (200, 298), (308, 340)], CYAN, cut=1.5) + spectrum(800, 620, 146 * k, 62 * k) + segs(P, 126 * k, 137 * k, [(-60, 60), (66, 114), (120, 240), (246, 294)], PINK, cut=1) + f'<circle cx="800" cy="620" r="{118 * k}" fill="url(#core)"/>' + wifi(800, 620 + 48 * k, 88 * k)


def orbit():
    """An iris held inside two crossed elliptical rings, like a gyroscope that never stops scanning."""
    back = front = ''
    for rot, c, c2 in ((-21, 'url(#lid)', CYAN), (21, 'url(#dil)', PINK)):
        P = Plane(800, 620, 63, rot, .00045); r, w = 610, 50
        for a, b in ((4, 58), (64, 116), (122, 176)): back += band(P, r - w, r, a, b, c, .55, 2) + band(P, r - w - 22, r - w - 13, a + 2, b - 2, c2, .5)
        front += band(P, r - w - 34, r + 38, 180, 360, '#0f0f24') + segs(P, r - w, r, [(184, 236), (242, 298), (304, 356)], c, cut=2) + segs(P, r - w - 22, r - w - 13, [(186, 354)], c2) + dots(P, r + 14, r + 28, 64, c2, .85, .3, 184, 356)
    return back + iris(272) + front


def almond(x0, x1, y, up, dn, n=120, tip=1.35):
    u = np.linspace(-1, 1, n); f = (1 - np.abs(u) ** 2) ** tip; x = (x0 + x1) / 2 + u * (x1 - x0) / 2; return np.stack([x, y - up * f], -1), np.stack([x, y + dn * f], -1)


def turn(p, a, c=(800, 620)): a = rad(a); d = p - np.array(c); return np.stack([c[0] + d[:, 0] * np.cos(a) - d[:, 1] * np.sin(a), c[1] + d[:, 0] * np.sin(a) + d[:, 1] * np.cos(a)], -1)


def lens():
    """A sharp almond eye with armoured lids around wide elliptical rings."""
    o = ''; T = -7
    def lid(x0, x1, u0, u1, d0, d1, col, col2, ua=(0, 1), da=(0, 1), op=1.):
        A, B = almond(x0, x1, 620, u1, d1); C, D = almond(x0, x1, 620, u0, d0); s = ''
        for (p, q), (a, b), c in (((A, C), ua, col), ((B, D), da, col2)):
            i, j = int(a * 119), int(b * 119); s += poly(np.concatenate([turn(p[i:j + 1], T), turn(q[i:j + 1][::-1], T)]), c, op)
        return s
    o += lid(110, 1490, 392, 440, 330, 366, 'url(#lid)', 'url(#dil)', (.0, .60), (.36, 1.)) + lid(110, 1490, 392, 440, 330, 366, 'url(#lid)', 'url(#dil)', (.625, .80), (.20, .335)) + lid(110, 1490, 392, 440, 330, 366, 'url(#lid)', 'url(#dil)', (.825, 1.), (0, .175))
    o += lid(190, 1410, 352, 359, 292, 299, CYAN, PINK, (.08, .92), (.08, .92), .9) + lid(20, 1580, 474, 480, 398, 404, BLUE, BLUE, (.22, .56), (.44, .78), .8) + lid(20, 1580, 474, 480, 398, 404, PINK, CYAN, (.58, .78), (.22, .42), .8)
    for s, e, r, c, w in ((208, 332, 404, CYAN, 9), (28, 152, 404, PINK, 9), (216, 324, 374, BLUE, 26), (36, 144, 374, DEEP, 26)):   # ellipses to the left and right of the iris
        P = Plane(800, 620, 46, T); o += band(P, r - w, r, s - 90 if s > 180 else s + 90 - 180, e - 90 if s > 180 else e - 90, c, .95, 2)
    return o + iris(262)


def ghost():
    """Wide elliptical rings, sliced and shifted like a broken signal: there, and not there."""
    def rings(m=None):
        P = Plane(800, 620, 52, 0); c = lambda x: m or x
        return segs(P, 566, 610, [(-34, 34), (146, 214)], c('url(#lid)'), cut=3) + segs(P, 580, 610, [(40, 86), (94, 140), (220, 266), (274, 320)], c(BLUE), cut=2) + (dots(P, 628, 642, 120, CYAN, .8, .35) if m is None else '') + segs(P, 486, 534, [(10, 80), (100, 170), (190, 260), (280, 350)], c(DEEP), cut=3) + segs(P, 452, 466, [(-60, 60), (120, 240)], c(PINK), cut=1)
    sl = [(200, 452, 0), (452, 486, 54), (486, 748, 0), (748, 768, -44), (768, 806, 26), (806, 1050, 0)]
    clip = ''.join(f'<clipPath id="s{i}"><rect x="0" y="{a}" width="1600" height="{b - a}"/></clipPath>' for i, (a, b, _) in enumerate(sl)); o = f'<g opacity=".4" transform="translate(-9 0)">{rings(CYAN)}</g><g opacity=".4" transform="translate(9 0)">{rings(PINK)}</g>{rings()}'
    return f'<defs>{clip}</defs>' + ''.join(f'<g clip-path="url(#s{i})"><g transform="translate({d} 0)">{o}</g></g>' for i, (a, b, d) in enumerate(sl)) + iris(268)


MARKS = {'orbit': orbit, 'lens': lens, 'ghost': ghost}


def full(m): return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 1600">{DEFS}<rect width="1600" height="1600" fill="url(#bg)"/><g filter="url(#glow)">{m()}</g><g filter="url(#soft)">{lettering()}</g></svg>'


if __name__ == '__main__':
    names = [a for a in sys.argv[1:] if a in MARKS] or list(MARKS); OUT.mkdir(parents=True, exist_ok=True)
    def go(n): s = full(MARKS[n]); (OUT / f'eye_{n}.svg').write_text(s, encoding='utf8'); png(s, OUT / f'eye_{n}.png', 1600, 1600); return n
    with ThreadPoolExecutor(3) as ex: print(*ex.map(go, names))
