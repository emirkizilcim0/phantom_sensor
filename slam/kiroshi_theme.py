"""Kiroshi Optics look and feel for the Pygame simulator: colours, the animated eye and the loading screen.

Everything here is drawn procedurally (no image files), so the same code renders the live UI, the window
icon and the README artwork (scripts/brand/render_assets.py). Drawing only: nothing here touches the models.
"""
from __future__ import annotations

import math
from optic_iris import Iris

# ---------------------------------------------------------------- palette (dark, neon cyan and magenta)
VOID = (12, 16, 31)            # deepest background
NIGHT = (20, 25, 43)         # panels
CARD = (32, 39, 63)          # cards and buttons
CARD_HI = (37, 55, 84)       # hovered card
EDGE = (60, 73, 103)          # hairlines
TEXT = (242, 247, 255)       # primary text
SUB = (182, 203, 226)        # secondary text
DIM = (141, 164, 190)          # disabled text
CYAN = (112, 207, 255)
BLUE = (77, 141, 255)
MAGENTA = (255, 104, 172)
VIOLET = (168, 92, 255)
MINT = (56, 230, 180)
AMBER = (255, 176, 64)
ALERT = (255, 134, 148)

# Display aliases only. Saved checkpoints, comparison IDs and CLI flags stay stable.
MODEL_NAMES = dict(default="Origin", t10="Pulse", temporal="Echo", mobile="Orbit", t26="Astra")
MODEL_INFO = {
    'default': ('F4', 'T06', 'Original search'),
    't10': ('F1', 'T10', 'Single listen'),
    'temporal': ('F2', 'T11', 'Over time'),
    'mobile': ('F3', 'T12', 'Across stops'),
    't26': ('F5', 'T26', 'One funnel'),
}


def hexc(c):
    return "#%02X%02X%02X" % tuple(c[:3])


def mix(a, b, u):
    u = max(0.0, min(1.0, u))
    return tuple(int(round(x + (y - x) * u)) for x, y in zip(a, b))


def _font(pg, size, bold=False, mono=False):
    names = "consolas,couriernew" if mono else "bahnschrift,segoeui,arial"
    return pg.font.SysFont(names, size, bold=bold)


def blur(pg, surf, k):
    """Cheap glow: shrink and enlarge with smoothing."""
    w, h = surf.get_size()
    small = pg.transform.smoothscale(surf, (max(1, w // k), max(1, h // k)))
    return pg.transform.smoothscale(small, (w, h))


def glow_circle(pg, surf, color, center, radius, width, strength=1.0, layers=4):
    """A neon stroke: a sharp line plus soft wider copies blended additively."""
    layer = pg.Surface(surf.get_size(), pg.SRCALPHA)
    for k in range(layers, 0, -1):
        a = int(38 * strength / k)
        pg.draw.circle(layer, (*color, a), center, radius, width + 3 * k)
    pg.draw.circle(layer, (*color, int(235 * min(strength, 1))), center, radius, width)
    surf.blit(layer, (0, 0), special_flags=pg.BLEND_RGBA_ADD)


def _arc(pg, surf, color, center, radius, a0, a1, width):
    """Arc between angles (radians, counter-clockwise, y up) drawn as a polyline (smoother than draw.arc)."""
    n = max(3, int(abs(a1 - a0) * radius / 4))
    pts = [(center[0] + radius * math.cos(a0 + (a1 - a0) * i / n),
            center[1] - radius * math.sin(a0 + (a1 - a0) * i / n)) for i in range(n + 1)]
    pg.draw.lines(surf, color, False, pts, width)


def wifi_icon(pg, surf, center, size, t, level=1.0, color=CYAN, live=True):
    """Wi-Fi glyph (dot and three arcs). With ``live`` the arcs light up in sequence like an outgoing wave."""
    cx, cy = center
    layer = pg.Surface(surf.get_size(), pg.SRCALPHA)
    base = cy + size * 0.45
    pg.draw.circle(layer, (*color, 255), (cx, base), max(2, int(size * 0.09)))
    for i in range(3):
        r = size * (0.3 + 0.26 * i)
        if live:
            phase = (t * 1.6 - i * 0.33) % 1.0
            on = 0.35 + 0.65 * max(0.0, 1 - abs(phase - 0.25) * 3)
        else:
            on = 0.6
        on *= 0.4 + 0.6 * max(0.0, min(1.0, level))
        w = max(2, int(size * 0.085))
        _arc(pg, layer, (*color, int(55 * on)), (cx, base), r, math.radians(42), math.radians(138), w + 3)
        _arc(pg, layer, (*mix(color, (255, 255, 255), 0.35 * on), int(255 * on)), (cx, base), r,
             math.radians(42), math.radians(138), max(2, w - 1))
    surf.blit(layer, (0, 0), special_flags=pg.BLEND_RGBA_ADD)


def almond(cx, cy, width, height, n=90):
    """Outline of an eye opening."""
    pts = []
    for i in range(n + 1):
        u = -1 + 2 * i / n
        pts.append((cx + u * width / 2, cy - (height / 2) * (1 - u * u) ** 0.85))
    for i in range(n + 1):
        u = 1 - 2 * i / n
        pts.append((cx + u * width / 2, cy + (height / 2) * 0.92 * (1 - u * u) ** 0.95))
    return pts


def draw_eye(pg, surf, center, radius, t, level=1.0, listening=True, lids=True):
    """The Kiroshi eye: a neon almond, segmented iris rings that turn at different speeds, a HUD tick ring,
    a sweeping scan line and a Wi-Fi glyph in the pupil. ``radius`` is the iris radius in pixels."""
    cx, cy = center
    R = radius
    size = surf.get_size()
    eye = pg.Surface(size, pg.SRCALPHA)
    # Iris glow and rings.
    for k in range(10, 0, -1):
        pg.draw.circle(eye, (*mix(VIOLET, MAGENTA, k / 10), int(9 + 2 * k)), center, int(R * (0.55 + 0.05 * k)))
    pg.draw.circle(eye, (*NIGHT, 255), center, int(R * 0.98))
    rings = [(0.92, CYAN, 3, 0.10, 6), (0.78, MAGENTA, 6, -0.22, 3), (0.64, CYAN, 3, 0.35, 4),
             (0.52, MAGENTA, 5, -0.5, 2), (0.42, BLUE, 2, 0.8, 5)]
    for frac, col, w, speed, parts in rings:
        r = R * frac
        span = 2 * math.pi / parts
        for p in range(parts):
            a0 = t * speed + p * span
            gap = 0.22 if parts > 2 else 0.5
            for k in (3, 2, 1):
                _arc(pg, eye, (*col, 30 // k), center, r, a0, a0 + span - gap, w + 4 * k)
            _arc(pg, eye, (*col, 235), center, r, a0, a0 + span - gap, w)
    # HUD ticks just outside the iris.
    for i in range(72):
        a = i * math.pi / 36 - t * 0.15
        long = i % 6 == 0
        r0, r1 = R * 1.04, R * (1.12 if long else 1.08)
        col = (*CYAN, 200 if long else 90)
        pg.draw.line(eye, col, (cx + r0 * math.cos(a), cy - r0 * math.sin(a)),
                     (cx + r1 * math.cos(a), cy - r1 * math.sin(a)), 2 if long else 1)
    # Pupil with the live Wi-Fi glyph.
    pg.draw.circle(eye, (*VOID, 255), center, int(R * 0.31))
    pg.draw.circle(eye, (*CYAN, 200), center, int(R * 0.31), 2)
    wifi_icon(pg, eye, (cx, cy - R * 0.06), R * 0.34, t, level, CYAN if listening else SUB, listening)
    # Scan line through the iris.
    y = cy + R * math.sin(t * 1.3)
    half = math.sqrt(max(R * R - (y - cy) ** 2, 0))
    pg.draw.line(eye, (*MAGENTA, 120), (cx - half, y), (cx + half, y), 2)
    # Glint.
    gx, gy = int(cx - R * 0.42), int(cy - R * 0.42)
    pg.draw.circle(eye, (255, 255, 255, 40), (gx, gy), max(2, int(R * 0.09)))
    pg.draw.circle(eye, (255, 255, 255, 170), (gx, gy), max(1, int(R * 0.035)))
    if lids:
        # Keep only what is inside the eye opening, then draw the neon lid line.
        shape = almond(cx, cy, R * 3.3, R * 2.25)
        mask = pg.Surface(size, pg.SRCALPHA)
        pg.draw.polygon(mask, (255, 255, 255, 255), shape)
        eye.blit(mask, (0, 0), special_flags=pg.BLEND_RGBA_MULT)
        sclera = pg.Surface(size, pg.SRCALPHA)
        pg.draw.polygon(sclera, (24, 14, 48, 235), shape)
        line = pg.Surface(size, pg.SRCALPHA)
        for k in range(5):                                  # thickness from nested anti-aliased outlines
            f = 1 + 0.004 * k
            pg.draw.aalines(line, (*mix(VIOLET, CYAN, 0.25), 255), True,
                            [(cx + (x - cx) * f, cy + (y - cy) * f) for x, y in shape])
        glow = blur(pg, line, 6)
        surf.blit(sclera, (0, 0))
        surf.blit(eye, (0, 0))
        surf.blit(glow, (0, 0), special_flags=pg.BLEND_RGBA_ADD)
        surf.blit(glow, (0, 0), special_flags=pg.BLEND_RGBA_ADD)
        surf.blit(line, (0, 0))
    else:
        surf.blit(eye, (0, 0))


def backdrop(pg, size, seed=4009):
    """Static background: deep gradient, faint perspective grid and a vignette."""
    import random
    w, h = size
    bg = pg.Surface(size)
    for y in range(h):
        u = y / max(h - 1, 1)
        bg.fill(mix((14, 10, 34), VOID, abs(u - 0.45) * 1.8), (0, y, w, 1))
    grid = pg.Surface(size, pg.SRCALPHA)
    horizon = h * 0.62
    for i in range(-24, 25):                              # floor grid converging to the horizon
        pg.draw.line(grid, (*VIOLET, 34), (w / 2 + i * 18, horizon), (w / 2 + i * 150, h), 1)
    for j in range(1, 14):
        y = horizon + (h - horizon) * (j / 13) ** 1.8
        pg.draw.line(grid, (*VIOLET, int(14 + 26 * j / 13)), (0, y), (w, y), 1)
    rnd = random.Random(seed)
    for _ in range(int(w * h / 2600)):                    # data specks
        x, y = rnd.randrange(w), rnd.randrange(int(horizon))
        c = CYAN if rnd.random() < 0.6 else MAGENTA
        grid.fill((*c, rnd.randrange(30, 120)), (x, y, 1 + (rnd.random() < 0.1), 1))
    bg.blit(grid, (0, 0))
    vig = pg.Surface(size, pg.SRCALPHA)
    for k in range(18):
        pg.draw.rect(vig, (0, 0, 0, 10), (k * 6, k * 5, w - k * 12, h - k * 10), 18)
    bg.blit(vig, (0, 0))
    return bg


class Splash:
    """Animated loading screen with live startup progress."""

    def __init__(self, pg, screen):
        self.pg, self.screen = pg, screen
        self.size = screen.get_size()
        self.bg = backdrop(pg, self.size)
        self.iris = Iris(pg, round(min(self.size)*.438))
        self.f_title = _font(pg, 48, True)
        self.f_sub = _font(pg, 19)
        self.f_msg = _font(pg, 16, mono=True)
        self.f_small = _font(pg, 13)
        self.log = []

    def frame(self, t, message="", ready=False):
        pg, s = self.pg, self.screen
        w, h = self.size
        if message and (not self.log or self.log[-1] != message):
            self.log = (self.log + [message])[-4:]
        s.blit(self.bg, (0, 0))
        R = min(w, h) * 0.19
        cx, cy = w / 2, h * 0.36
        self.iris.draw(s,(cx,cy),t)
        for side in (-1,1):
            x = cx+side*R*1.25
            pg.draw.aalines(s, CYAN if side<0 else MAGENTA,False,
                            [(x,cy),(x+side*63,cy),(x+side*89,cy-26),(x+side*202,cy-26)])
            for j in range(12):
                pg.draw.line(s, SUB if j%4==0 else EDGE, (x+side*(89+j*10),cy-32),
                             (x+side*(89+j*10),cy-38-5*(j%4==0)),2)
        title = "K I R O S H I    O P T I C S"
        img = self.f_title.render(title, True, TEXT)
        glow = self.f_title.render(title, True, MAGENTA)
        y = cy + R * 1.45
        for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2)):
            glow.set_alpha(60)
            s.blit(glow, glow.get_rect(center=(cx + dx, y + dy)))
        s.blit(img, img.get_rect(center=(cx, y)))
        sub = self.f_sub.render("Indoor search     /     Mobile Wi-Fi sensing     +     LiDAR mapping",
                                True, SUB)
        s.blit(sub, sub.get_rect(center=(cx, y + 46)))
        # Progress: an indeterminate neon bar, full when ready.
        bw, by = min(560, w * 0.5), y + 92
        pg.draw.rect(s, CARD, (cx - bw / 2, by, bw, 6), border_radius=3)
        if ready:
            pg.draw.rect(s, MINT, (cx - bw / 2, by, bw, 6), border_radius=3)
        else:
            u = (t * 0.55) % 1.0
            seg = bw * 0.28
            x0 = cx - bw / 2 + (bw + seg) * u - seg
            a, b = max(x0, cx - bw / 2), min(x0 + seg, cx + bw / 2)
            if b > a:
                pg.draw.rect(s, CYAN, (a, by, b - a, 6), border_radius=3)
        for i, line in enumerate(self.log):
            last = i == len(self.log) - 1
            col = (MINT if ready else CYAN) if last else DIM
            dots = "." * (int(t * 3) % 4) if last and not ready else ""
            img = self.f_msg.render(("> " if last else "  ") + line + dots, True, col)
            s.blit(img, img.get_rect(center=(cx, by + 30 + 22 * i)))
        hint = "Press any key to enter" if ready else "Loading the trained models and the radio simulation"
        img = self.f_small.render(hint, True, TEXT if ready else SUB)
        img.set_alpha(int(160 + 95 * math.sin(t * 4))) if ready else None
        s.blit(img, img.get_rect(center=(cx, h - 62)))


def icon(pg, size=64):
    """Small eye for the window icon."""
    surf = pg.Surface((size, size), pg.SRCALPHA)
    Iris(pg,size).draw(surf,(size//2,size//2),.7)
    return surf
