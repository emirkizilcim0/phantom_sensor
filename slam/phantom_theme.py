"""Phantom Sensor look and feel for the Pygame simulator: colours, the animated mark and the loading screen.

Everything here is drawn procedurally (no image files), so the same code renders the live UI, the window
icon and the README artwork (scripts/brand/render_assets.py). Drawing only: nothing here touches the models.
"""
from __future__ import annotations

import math
from pathlib import Path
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

NAME = "Phantom Sensor"
SUBTITLE = "Map-free Mobile Wi-Fi CSI and LiDAR Human Search and Location Detection"

# Display aliases only. Saved checkpoints, comparison IDs and CLI flags stay stable.
MODEL_NAMES = dict(default="Origin", t10="Pulse", temporal="Echo", mobile="Orbit", t26="Lunar")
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
        title = "P H A N T O M    S E N S O R"
        img = self.f_title.render(title, True, TEXT)
        glow = self.f_title.render(title, True, MAGENTA)
        y = cy + R * 1.45
        for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2)):
            glow.set_alpha(60)
            s.blit(glow, glow.get_rect(center=(cx + dx, y + dy)))
        s.blit(img, img.get_rect(center=(cx, y)))
        sub = self.f_sub.render(SUBTITLE, True, SUB)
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
    """The simplified mark for the window icon."""
    image = pg.image.load(str(Path(__file__).resolve().parents[1] / "docs/assets/phantom_icon.png"))
    return pg.transform.smoothscale(image, (size, size))
