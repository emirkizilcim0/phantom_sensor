"""The Phantom Sensor mark: a layered circle with an eye in it and two orbits turning around the eye. Used by the 3-D scenes, the ending and the logo files.

Units: the outer circle has radius 1, x right, y up, z towards the viewer. Colours are names, or (gradient, 0..1); srgb() and lin() turn them into numbers.
"""
import math
import numpy as np

SR = dict(C=(125, 255, 240), B=(108, 196, 255), P=(255, 126, 240), D=(185, 60, 150), W=(244, 244, 252), K=(13, 13, 30))
LN = dict(C=(.0001, .831, .818), B=(.0005, .270, 1.609), P=(1.172, .0002, .826), D=(.368, .027, .221), W=(2.46, 3.11, 5.29), K=(.0095, .0083, .0178))        # light that the film's colour transform (AgX) shows as the logo's own colours
GR = dict(lid=(('C', 0), ('B', .45), ('P', 1)), dil=(('P', 0), ('D', .55), ('B', 1)))
IRIS, ORB = .365, .79


def _col(c, T):
    if isinstance(c, str): return T[c]
    g, t = GR[c[0]], min(1, max(0, c[1])); i = 0 if t < g[1][1] else 1; (a, ta), (b, tb) = g[i], g[i + 1]; u = (t - ta) / (tb - ta); return tuple(p + (q - p) * u for p, q in zip(T[a], T[b]))
srgb = lambda c: tuple(int(v + .5) for v in _col(c, SR))
lin = lambda c: _col(c, LN)
SPEC = [min(1, max(.15, .45 + .28 * math.sin(q * .55 + 1) + .20 * math.sin(q * 1.27) + .12 * r)) for q, r in enumerate(np.random.default_rng(3).random(52))]


def pol(r, a): a = np.radians(np.asarray(a, float)); return np.stack([r * np.cos(a), r * np.sin(a)], -1)
def band(r0, r1, a, b, cut=0., st=2.): n = max(2, int(abs(b - a) / st) + 1); return np.concatenate([pol(r1, np.linspace(a + cut, b - cut, n)), pol(r0, np.linspace(b, a, n))])
def around(r0, r1, spans, grad, cut, st, step=10):
    """Band whose colour runs across the mark from lower left to upper right."""
    o = []
    for a, b in spans:
        n = max(1, round((b - a) / step)); e = np.linspace(a, b, n + 1)
        for i, (u, v) in enumerate(zip(e, e[1:])): m = math.radians((u + v) / 2); q = band(r0, r1, u, v + (.25 if v < b else 0), 0, st); o.append((q, (grad, .5 + .5 * (math.cos(m) * .87 + math.sin(m) * .5))))
    return o


BEZEL = ((-62, 20), (26, 64), (70, 148), (154, 170), (176, 214), (220, 292))
def flat(fine=1., st=2.):
    """Everything that lies in the plane of the circle, back to front: (layer, polygon, colour, opacity)."""
    o = []; add = lambda l, q, c, a=1.: o.append((l, q, c, a)); N = lambda n: max(12, int(n * fine))
    for a in range(0, 360, 60): add('edge', band(.984, 1., a, a + 60, 0, st), 'B')
    n = N(180); [add('ticks', band(.940 if i % 5 else .930, .968, i * 360 / n, (i + .38) * 360 / n), 'C' if i % 5 == 0 else 'B', 1. if i % 5 == 0 else .75) for i in range(n)]
    [add('bezel', q, c) for q, c in around(.846, .914, BEZEL, 'lid', 1, st)]
    for a, b in ((-150, -96), (-84, -30), (30, 84), (96, 150)): add('line', band(.818, .829, a, b, 0, st), 'P')
    n = N(96); [add('dots', band(.772, .790, i * 360 / n, (i + .42) * 360 / n), 'D') for i in range(n)]
    for r in (.725, .635, .545, .455): [add('grid', band(r - .0022, r + .0022, a, a + 60, 0, st), 'B', .30) for a in range(0, 360, 60)]
    n = N(72); [add('grid', band(.440 if i % 6 else .425, .470 if i % 6 else .745, i * 360 / n - (.5 if i % 6 else .22), i * 360 / n + (.5 if i % 6 else .22)), 'B', .55 if i % 6 else .26) for i in range(n)]
    for r0, r1, a, b, c, k in ((.665, .705, 98, 142, 'D', .62), (.665, .705, 278, 322, 'B', .42), (.575, .615, 38, 82, 'P', .40), (.575, .615, 218, 262, 'C', .36), (.490, .525, 150, 206, 'B', .45), (.490, .525, -30, 26, 'D', .65)): [add('arcs', band(r0, r1, u, u + 4.5, 0, st), c, k) for u in np.arange(a, b, 6)]
    k = IRIS; add('disc', pol(k * 1.05, np.linspace(0, 354, 60)), 'K'); n = N(100)
    [add('scale', band(k * .952, k, i * 360 / n, (i + .4) * 360 / n), 'B') for i in range(n)]
    for a, b in ((20, 118), (128, 160), (200, 298), (308, 340)): add('cyan', band(k * .864, k * .916, a, b, 1.5, st), 'C')
    for i, v in enumerate(SPEC): m = i / 52; a = 90 + (i + .5) * 360 / 52; add('bars', band(k * .584, k * (.584 + .248 * v), a - 2.1, a + 2.1), 'C' if m < .2 or m > .8 else 'B' if m < .36 or m > .64 else 'P')
    for a, b in ((-60, 60), (66, 114), (120, 240), (246, 294)): add('pink', band(k * .504, k * .550, a, b, 1, st), 'P')
    c = np.array([0, -.205 * k])
    for r, col in ((.40, 'C'), (.72, 'B'), (1.04, 'P')): add('wifi', band(k * .375 * (r - .085), k * .375 * (r + .085), 47, 133, -3, st) + c, col)
    add('wifi', pol(k * .057, np.linspace(0, 345, 24)) + c, 'C'); return o


def orbits(turn=(0., 0.), tilt=(63., 63.), slide=(0., 0.), per=.32, seg=9., fine=1.):
    """The two orbits in space, as flat pieces sorted from far to near: (depth, polygon, colour, opacity). They never leave the circle."""
    o = []; w = np.radians
    for i, (base, g, c2) in enumerate(((-21, 'lid', 'C'), (21, 'dil', 'P'))):
        t, r_ = w(tilt[i]), w(base + turn[i])
        def P(r, a):
            a = w(np.asarray(a, float)); x, y0 = r * np.cos(a), r * np.sin(a); y, z = y0 * np.cos(t), -y0 * np.sin(t); k = 1 / (1 - per * z); return np.stack([x * k * np.cos(r_) - y * k * np.sin(r_), x * k * np.sin(r_) + y * k * np.cos(r_)], -1), z
        def bd(r0, r1, a, b, n=5): p, z = P(r1, np.linspace(a, b, n)); q, y = P(r0, np.linspace(b, a, n)); return np.concatenate([p, q]), float((z.mean() + y.mean()) / 2)
        s = slide[i]; R = ORB; n = int(120 * fine); D = 360 / n                 # the ring is cut into slices; each slice is drawn as one, dark bed first
        for a in np.arange(0, 360, seg):
            q, z = bd(R - .165, R + .006, a + s, a + s + seg); z += .05 * i; L = [(z, q, 'K', 1.)]
            for a0, a1 in ((4, 56), (62, 118), (124, 176), (184, 236), (242, 298), (304, 356)):
                u, v = max(a, a0), min(a + seg, a1)
                if v - u > .05: e, h = .3 * (v < a1), .3 * (u > a0); q = bd(R - .105, R - .030, u + s - h, v + s + e)[0]; L += [(z, q, (g, .5 + q[:, 0].mean() / 1.6), 1.), (z, bd(R - .145, R - .130, u + s - h, v + s + e)[0], c2, 1.)]
            for j in range(math.ceil(a / D - 1e-9), math.ceil((a + seg) / D - 1e-9)): L.append((z, bd(R - .018, R - .002, j * D + s, (j + .4) * D + s, 2)[0], c2, .9))
            o += L
    return sorted(o, key=lambda v: v[0])


if __name__ == '__main__':                                                  # nothing may leave the circle, at any moment of the spin
    m = max(np.hypot(*q.T).max() for t in range(0, 360, 6) for _, q, _, _ in orbits((t, -t), (50 + t % 25, 70)))
    print('orbits reach %.3f, inner edge of the frame .846, flat layers reach %.3f' % (m, max(np.hypot(*q.T).max() for _, q, _, _ in flat()))); assert m < .846
