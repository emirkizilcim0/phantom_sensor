"""The Phantom Sensor mark for the simulator, drawn from the logo's own geometry (phantom_mark.py).

The circle, the eye and the two orbits are rasterized once per size. While running, the orbits slide around the
eye (large sizes only) and the Wi-Fi arcs in the pupil pulse with the presence score.
"""
import math
import cv2
import numpy as np
import phantom_mark as pm

ICE = (103, 205, 255)
PINK = (255, 83, 166)
EYE = ('disc', 'scale', 'cyan', 'bars', 'pink')
STEPS, STEP = 60, 3.                                # orbit animation: 60 cached frames, 3 degrees each (loops at 180)
SHIFT = 4                                           # sub-pixel bits for cv2


class Iris:
    def __init__(self, pg, diameter):
        self.pg, self.n = pg, diameter
        self.ss = 4 if diameter < 128 else 3 if diameter < 300 else 2
        self.m = diameter * self.ss
        self.R = self.m / 2 / 1.09                  # room for the glow
        flat = pm.flat(st=3.)
        self.small = diameter < 96                  # header size: fewer, larger shapes so the Wi-Fi icon stays readable
        if self.small:
            grow = dict(disc=1.45, cyan=1.45, wifi=2.3)
            flat = [(layer, q * grow.get(layer, 1.), c, a) for layer, q, c, a in flat
                    if layer in ('edge', 'bezel', 'disc', 'cyan', 'wifi')]
        m = self.m
        y, x = np.mgrid[:m, :m].astype(np.float32)
        r = np.hypot(x + .5 - m / 2, y + .5 - m / 2) / self.R
        back = np.zeros((m, m, 4), np.float32)      # the dark glass, a little lighter in the middle
        u = np.clip(r / .84, 0, 1)[..., None]
        back[..., :3] = np.array((35, 53, 106)) * (1 - u) + np.array((11, 11, 26)) * u
        back[..., 3] = 255
        back[r > 1.008] = 0
        for layer, q, c, a in flat:
            if layer not in EYE and layer != 'wifi':
                self._poly(back, q, c, a)
        halo = np.exp(-(np.clip(r - 1, 0, None) / .035) ** 2) * 105 * (r > 1.0)
        glow = np.dstack([np.full_like(r, v) * halo / 255 for v in (108, 196, 255)] + [halo])
        self.back = self._surface(back + glow * (1 - back[..., 3:] / 255))
        eye = np.zeros((m, m, 4), np.float32)
        for layer, q, c, a in flat:
            if layer in EYE:
                self._poly(eye, q, c, a)
        self.eye = self._surface(eye)
        wifi = [q for layer, q, _, _ in flat if layer == 'wifi']      # three arcs, then the dot
        self.wifi = []
        for q, c in zip(wifi, ('C', 'B', 'P', 'C')):
            im = np.zeros((m, m, 4), np.float32)
            self._poly(im, q, c, 1.)
            self.wifi.append(self._surface(im))
        self.frames = {}

    def _poly(self, im, q, c, a=1.):
        """Fill one polygon (premultiplied RGBA)."""
        pts = np.round((np.stack([self.m / 2 + q[:, 0] * self.R, self.m / 2 - q[:, 1] * self.R], -1) - .5)
                       * (1 << SHIFT)).astype(np.int32)
        rgb = np.array(pm.srgb(c), np.float32)
        if a >= 1:
            cv2.fillPoly(im, [pts], (*map(float, rgb), 255.), cv2.LINE_8, SHIFT)
            return
        x0, y0 = np.maximum((pts.min(0) >> SHIFT) - 1, 0)
        x1, y1 = (pts.max(0) >> SHIFT) + 2
        part = im[y0:y1, x0:x1]
        mask = np.zeros(part.shape[:2], np.uint8)
        cv2.fillPoly(mask, [pts - np.array((x0, y0)) * (1 << SHIFT)], 1, cv2.LINE_8, SHIFT)
        on = mask > 0
        part[on] = part[on] * (1 - a) + np.array((*rgb, 255), np.float32) * a

    def _surface(self, im):
        im = cv2.resize(im, (self.n, self.n), interpolation=cv2.INTER_AREA)
        alpha = im[..., 3:]
        im = np.concatenate([im[..., :3] * 255 / np.maximum(alpha, 1), alpha], -1)
        return self.pg.image.frombuffer(np.clip(im, 0, 255).astype(np.uint8).tobytes(), (self.n, self.n), 'RGBA').copy()

    def _orbits(self, k):
        """The orbits behind and in front of the eye, for animation step k."""
        if k not in self.frames:
            far, near = (np.zeros((self.m, self.m, 4), np.float32) for _ in range(2))
            for z, q, c, _ in pm.orbits(slide=(k * STEP, -k * STEP)):
                if z >= 0:
                    self._poly(near, q, c)
                elif not self.small:                               # farther pieces are dimmer
                    self._poly(far, q, 'K')
                    if c != 'K':
                        self._poly(far, q, c, .62)
            self.frames[k] = self._surface(far), self._surface(near)
        return self.frames[k]

    def draw(self, screen, center, t, strength=1., live=True):
        rect = self.back.get_rect(center=center)
        far, near = self._orbits(int(t * 45 / STEP) % STEPS if self.n >= 96 and live else 0)
        screen.blit(self.back, rect)
        screen.blit(far, rect)
        screen.blit(self.eye, rect)
        for i, arc in enumerate(self.wifi):
            pulse = .55 + .45 * math.sin(((t * 1.5 - i / 3) % 1) * math.tau) if live else .25
            level = 1. if i == 3 else (.33 + .67 * strength) * (.45 + .55 * pulse)
            arc.set_alpha(round(255 * level))
            screen.blit(arc, rect)
        screen.blit(near, rect)
