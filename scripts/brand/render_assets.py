"""Render the Phantom Sensor artwork for the README.

    python -B scripts/brand/render_assets.py            # writes docs/assets/phantom_*.png / .gif

Outputs: phantom_banner.png (README header), phantom_logo.png, phantom_social.png (GitHub preview card), phantom_eye.gif
(looping mark), phantom_loading.gif (the simulator's loading screen). The pictures come from the logo's vector geometry,
the animations from the simulator's own drawing code (slam/optic_iris.py, slam/phantom_theme.py).
"""
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "slam"), str(Path(__file__).resolve().parent)]

import pygame as pg  # noqa: E402
from PIL import Image  # noqa: E402

import phantom_theme as th  # noqa: E402
from phantom_circle import mark  # noqa: E402
from phantom_eye import DEFS, lettering  # noqa: E402
from phantom_logo import png, words  # noqa: E402

OUT = ROOT / "docs" / "assets"
LINES = "Map-free Mobile Wi-Fi CSI and LiDAR", "Human Search and Location Detection"


def card(name, w, h, eye, text, at, size):
    """Mark on the left, name and full title on the right. eye: x, y, scale. text: x, y, scale of the lettering."""
    cx = text[0] + 800 * text[2]
    body = f'<rect width="{w}" height="{h}" fill="#0d0d1e"/>' \
           f'<g transform="translate({eye[0] - 800 * eye[2]} {eye[1] - 620 * eye[2]}) scale({eye[2]})"><g filter="url(#glow)">{mark()}</g></g>' \
           f'<g transform="translate({text[0]} {text[1]}) scale({text[2]})"><g filter="url(#soft)">{lettering()}</g></g>'
    for i, line in enumerate(LINES):
        body += words(line, cx, at + i * size * 1.35, size, "#c9dcf2")[0]
    png(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}">{DEFS}{body}</svg>', OUT / name, w, h)


def to_pil(surf):
    return Image.frombytes("RGB", surf.get_size(), pg.image.tostring(surf, "RGB"))


def save_gif(frames, path, ms):
    pal = [f.convert("P", palette=Image.ADAPTIVE, colors=128) for f in frames]
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=ms, loop=0, optimize=True, disposal=2)


def eye_gif(n=60, size=(480, 300)):
    frames = []
    bg = th.backdrop(pg, size)
    iris = th.Iris(pg, 286)
    for i in range(n):
        s = pg.Surface(size)
        s.blit(bg, (0, 0))
        iris.draw(s, (size[0] // 2, size[1] // 2), 4.0 * i / n, 0.75 + 0.25 * math.sin(2 * math.pi * i / n), True)
        frames.append(to_pil(s))
    save_gif(frames, OUT / "phantom_eye.gif", 66)


def loading_gif(n=54, size=(1340, 840), scale=0.6):
    screen = pg.Surface(size)
    sp = th.Splash(pg, screen)
    steps = ["Loading the building", "Generating the walks of 4 people",
             "Loading the models (LiDAR DR-SPAAM, Wi-Fi, presence + localization networks)",
             "Starting the radio simulation (Sionna ray tracing)", "All models loaded  ·  radio link ready"]
    frames = []
    for i in range(n):
        k = min(len(steps) - 1, i * len(steps) // (n - 8))
        sp.frame(4.0 * i / n, steps[k], ready=k == len(steps) - 1)
        small = pg.transform.smoothscale(screen, (int(size[0] * scale), int(size[1] * scale)))
        frames.append(to_pil(small))
    save_gif(frames, OUT / "phantom_loading.gif", 70)


def main():
    pg.init()
    pg.display.set_mode((1, 1))
    OUT.mkdir(parents=True, exist_ok=True)
    logo = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 1600">{DEFS}<rect width="1600" height="1600" fill="url(#bg)"/>' \
           f'<g filter="url(#glow)">{mark()}</g><g filter="url(#soft)" transform="translate(0 20)">{lettering()}</g></svg>'
    with ThreadPoolExecutor(3) as ex:
        jobs = [ex.submit(card, "phantom_banner.png", 1600, 520, (330, 260, .39), (480, -794, .70), 380, 36),
                ex.submit(card, "phantom_social.png", 1280, 640, (280, 320, .36), (390, -580, .61), 432, 34),
                ex.submit(png, logo, OUT / "phantom_logo.png", 1024, 1024)]
        eye_gif()
        loading_gif()
        for j in jobs:
            j.result()
    for p in sorted(OUT.glob("phantom_*")):
        print(f"{p.relative_to(ROOT)}  {p.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
