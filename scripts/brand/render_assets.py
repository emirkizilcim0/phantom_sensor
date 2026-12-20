"""Render the Kiroshi Optics artwork for the README from slam/kiroshi_theme.py (procedural, no source images).

    python -B scripts/brand/render_assets.py            # writes docs/assets/kiroshi_*.png / .gif

Outputs: kiroshi_banner.png (README header), kiroshi_logo.png, kiroshi_eye.gif (looping eye),
kiroshi_loading.gif (the simulator's loading screen).
"""
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "slam"))

import pygame as pg  # noqa: E402
from PIL import Image  # noqa: E402

import kiroshi_theme as th  # noqa: E402

OUT = ROOT / "docs" / "assets"


def to_pil(surf):
    return Image.frombytes("RGB", surf.get_size(), pg.image.tostring(surf, "RGB"))


def save_gif(frames, path, ms):
    pal = [f.convert("P", palette=Image.ADAPTIVE, colors=128) for f in frames]
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=ms, loop=0, optimize=True, disposal=2)


def banner():
    w, h = 1600, 520
    s = pg.Surface((w, h))
    s.blit(th.backdrop(pg, (w, h)), (0, 0))
    th.Iris(pg,402).draw(s,(400,h//2),1.15)
    big = th._font(pg, 78, True)
    for dx, dy in ((-3, 0), (3, 0), (0, -3), (0, 3)):
        g = big.render("KIROSHI OPTICS", True, th.MAGENTA)
        g.set_alpha(70)
        s.blit(g, (760 + dx, 150 + dy))
    s.blit(big.render("KIROSHI OPTICS", True, th.TEXT), (760, 150))
    s.blit(th._font(pg, 27).render("Through-wall person sensing for a search robot", True, th.CYAN), (764, 250))
    s.blit(th._font(pg, 21).render("One Wi-Fi link  ·  2-D LiDAR  ·  trained neural networks  ·  smoke and fog",
                                   True, th.SUB), (764, 296))
    pg.draw.line(s, th.MAGENTA, (764, 346), (1480, 346), 2)
    return s


def logo(size=512):
    s = pg.Surface((size, size))
    s.blit(th.backdrop(pg, (size, size)), (0, 0))
    th.Iris(pg,int(size*.68)).draw(s,(size//2,int(size*.43)),1.15)
    f = th._font(pg, int(size * 0.075), True)
    img = f.render("K I R O S H I", True, th.TEXT)
    s.blit(img, img.get_rect(center=(size / 2, size * 0.83)))
    return s


def eye_gif(n=60, size=(480, 300)):
    frames = []
    bg = th.backdrop(pg, size)
    iris = th.Iris(pg,270)
    for i in range(n):
        t = 4.0 * i / n
        s = pg.Surface(size)
        s.blit(bg, (0, 0))
        iris.draw(s, (size[0] // 2, size[1] // 2), t, 0.75 + 0.25 * math.sin(2 * math.pi * i / n), True)
        frames.append(to_pil(s))
    save_gif(frames, OUT / "kiroshi_eye.gif", 66)


def loading_gif(n=54, size=(1340, 840), scale=0.6):
    screen = pg.Surface(size)
    sp = th.Splash(pg, screen)
    steps = ["Loading the building", "Generating the walks of 4 people",
             "Loading the models (LiDAR DR-SPAAM, Wi-Fi, presence + localization networks)",
             "Starting the radio simulation (Sionna ray tracing)", "All models loaded  ·  radio link ready"]
    frames = []
    for i in range(n):
        k = min(len(steps) - 1, i * len(steps) // (n - 8))
        sp.frame(3.6 * i / n, steps[k], ready=k == len(steps) - 1)
        small = pg.transform.smoothscale(screen, (int(size[0] * scale), int(size[1] * scale)))
        frames.append(to_pil(small))
    save_gif(frames, OUT / "kiroshi_loading.gif", 70)


def main():
    pg.init()
    pg.display.set_mode((1, 1))
    OUT.mkdir(parents=True, exist_ok=True)
    pg.image.save(banner(), str(OUT / "kiroshi_banner.png"))
    pg.image.save(logo(), str(OUT / "kiroshi_logo.png"))
    eye_gif()
    loading_gif()
    for p in sorted(OUT.glob("kiroshi_*")):
        print(f"{p.relative_to(ROOT)}  {p.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
