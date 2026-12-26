"""The Phantom Sensor logo: a full circle, many layers, two orbits held inside it.      python -B scripts/brand/phantom_circle.py [test]"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'slam'))
import phantom_mark as eye
from phantom_eye import DEFS, lettering, VOID
from phantom_logo import png, OUT

X = lambda c: '#%02x%02x%02x' % eye.srgb(c)
def poly(q, c, a=1.): return f'<path d="M{"L".join(f"{800 + x * 560:.1f} {620 - y * 560:.1f}" for x, y in q)}Z" fill="{X(c)}" opacity="{a}"/>'


def mark(base=True):
    F = eye.flat(st=1.5); O = eye.orbits(seg=4.5); eyes = ('disc', 'scale', 'cyan', 'bars', 'pink', 'wifi')
    b = '<circle cx="800" cy="620" r="566" fill="#0b0b1a"/><circle cx="800" cy="620" r="470" fill="url(#well)"/>' if base else ''
    return '<defs><radialGradient id="well" gradientUnits="userSpaceOnUse" cx="800" cy="620" r="470"><stop offset="0" stop-color="#23356a"/><stop offset=".55" stop-color="#171a3c"/><stop offset="1" stop-color="#0b0b1a"/></radialGradient></defs>' + b + \
        ''.join(poly(q, c, a) for l, q, c, a in F if l not in eyes) + ''.join(poly(q, c, a if c == 'K' else a * .62) for z, q, c, a in O if z < 0) + ''.join(poly(q, c, a) for l, q, c, a in F if l in eyes) + ''.join(poly(q, c, a) for z, q, c, a in O if z >= 0)


if __name__ == '__main__':
    s = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 1600">{DEFS}<rect width="1600" height="1600" fill="url(#bg)"/><g filter="url(#glow)">{mark()}</g><g filter="url(#soft)" transform="translate(0 20)">{lettering()}</g></svg>'
    (OUT / 'circle.svg').write_text(s, encoding='utf8'); png(s, OUT / 'circle.png', 1600, 1600)
