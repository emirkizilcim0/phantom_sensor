"""Drive the robot yourself: LiDAR SLAM + continuous CSI person sensing on an S3DIS floor plan.

One fixed ESP32 Tx on a wall, one ESP32 Rx on the robot, a person walking on their own.

    python slam/robot_rx_pygame.py
    python slam/robot_rx_pygame.py --area Area_1 --window -21.6 3 -8 17 --tx -14.6 10.2

Keys:  W/S or Up/Down drive   A/D or Left/Right turn   P person leaves/returns
       T truth on/off   H heading-up view   +/- zoom   Esc quit

Models (slam/person_fusion.py): a DR-SPAAM-style LiDAR network sees the person directly (LoS); the
learned CSI head decides every 0.25 s whether a moving person disturbs the Tx -> robot link (NLoS
when LiDAR does not see them); a Bayes tracker keeps where they can be. CSI streams by itself
whenever the robot stands still (0.4 s after you release the keys). While you drive there is no
CSI reading: a moving receiver cannot be compared with an empty reference. Ray tracing is slower
than real time, so the simulated clock runs slower while the robot senses.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "slam"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from robot_rx_interactive import SCAN_DT, Simulator  # noqa: E402
from simulation import s3dis_robot_mission as sim  # noqa: E402

W, H, MAP = 1340, 840, 840
GREEN, RED, BLUE, TX_COL, GRAY = (22, 163, 74), (220, 38, 38), (31, 78, 156), (176, 50, 159), (80, 80, 80)


class Window:
    def __init__(self, args):
        import pygame

        self.pg, self.args = pygame, args
        pygame.init()
        pygame.display.set_caption("Robot Rx simulator - W/A/S/D drive; CSI senses whenever the robot stands still")
        self.screen = pygame.display.set_mode((W, H))
        self.font = pygame.font.SysFont("consolas", 16)
        self.small = pygame.font.SysFont("consolas", 13)
        self.big = pygame.font.SysFont("consolas", 18, bold=True)
        self.show_truth, self.heading_up = True, False
        self.sim = Simulator(args, status=self.status)

    def status(self, message):
        print(message, flush=True)
        self.screen.fill((235, 238, 242))
        self.screen.blit(self.big.render(message, True, (20, 20, 20)), (30, 30))
        self.pg.display.flip()
        self.pg.event.pump()

    # ------------------------------------------------------------------ drawing
    def px(self, rel):
        s = MAP / (2 * self.args.view)
        rel = np.atleast_2d(rel)
        return np.column_stack([MAP / 2 + rel[:, 0] * s, MAP / 2 - rel[:, 1] * s])

    def draw(self):
        pg, S, o = self.pg, self.sim, self.sim.out
        robot, v = o["robot"], self.args.view
        a = np.pi / 2 - o["heading"] if self.heading_up else 0.0
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        rel = lambda xy: (np.atleast_2d(xy) - robot) @ R.T
        n = 280
        g = np.linspace(-v, v, n)
        gx, gy = np.meshgrid(g, g[::-1])
        world = np.column_stack([gx.ravel(), gy.ravel()]) @ R + robot
        r, c = S.slam.pixel(S.map_to_slam(world))
        gray = S.slam.raw_map()[r, c].reshape(n, n)
        self.screen.blit(pg.transform.scale(pg.surfarray.make_surface(np.repeat(gray.T[:, :, None], 3, 2)), (MAP, MAP)), (0, 0))
        s = MAP / (2 * v)
        for m in range(-int(v), int(v) + 1, 2):
            x, y = MAP / 2 + m * s, MAP / 2 - m * s
            pg.draw.line(self.screen, (200, 205, 215), (x, 0), (x, MAP), 1)
            pg.draw.line(self.screen, (200, 205, 215), (0, y), (MAP, y), 1)
            self.screen.blit(self.small.render(f"{m}", True, (90, 90, 110)), (x + 2, MAP - 16))
            self.screen.blit(self.small.render(f"{m}", True, (90, 90, 110)), (2, y + 2))
        # Where the person can be (the tracker's belief) while they are reported NLoS.
        if o["status"] == "NLoS":
            b = o["belief"] / max(o["belief"].max(), 1e-12)
            cs = int(np.ceil(s * S.fusion.tracker.cell))
            shade = pg.Surface((MAP, MAP), pg.SRCALPHA)
            for (x, y), w in zip(self.px(rel(S.cells)), b):
                if w > 0.05 and -cs <= x < MAP + cs and -cs <= y < MAP + cs:
                    shade.fill((240, 120, 40, int(30 + 150 * w)), (x - cs / 2, y - cs / 2, cs, cs))
            self.screen.blit(shade, (0, 0))
            if o["region"] is not None:
                lo = np.asarray(o["region"], float)
                corners = [lo, (lo[0] + 1, lo[1]), lo + 1, (lo[0], lo[1] + 1)]
                pg.draw.polygon(self.screen, RED, self.px(rel(corners)), 2)
        # CSI sensing zone while still: the Tx -> Rx ellipse where a moving person is caught best.
        cv = S.csi_view()
        if cv["state"] == "streaming" and S.fusion.csi is not None:
            self.ellipse(rel, S.tx[:2], S.fusion.csi["rx"], 0.5, (176, 50, 159))
        tr = np.asarray(S.slam.trajectory[-800:], float)
        if len(tr) > 1:
            pg.draw.lines(self.screen, (120, 120, 120), False, self.px(rel(S.slam_to_map(tr))), 1)
        for x, y in self.px(rel(o["pts"]))[::2]:
            if 0 <= x < MAP and 0 <= y < MAP:
                self.screen.fill((42, 157, 244), (int(x), int(y), 2, 2))
        tx = self.px(rel(S.tx[:2]))[0]
        self.dashed((MAP / 2, MAP / 2), tx, TX_COL)
        pg.draw.polygon(self.screen, TX_COL, [(tx[0], tx[1] - 10), (tx[0] - 9, tx[1] + 7), (tx[0] + 9, tx[1] + 7)])
        if self.show_truth and S.present:
            pg.draw.circle(self.screen, (110, 200, 140), self.px(rel(o["person"]))[0], 7)
        if o["est"] is not None:
            ep = self.px(rel(o["est"]))[0]
            col = GREEN if o["status"] == "LoS" else RED
            pg.draw.line(self.screen, col, (MAP / 2, MAP / 2), ep, 3)
            pg.draw.circle(self.screen, col, ep, 13, 3)
            unc = "" if o["status"] == "LoS" else f" +-{o['spread']:.1f}"
            self.screen.blit(self.big.render(f"{o['status']} ({o['source']})  {o['dist']:.1f}{unc} m", True, col,
                                             (255, 255, 255)), (ep[0] + 14, ep[1] - 26))
        f = self.px(rel(robot + 0.8 * np.array([np.cos(o["heading"]), np.sin(o["heading"])])))[0]
        pg.draw.line(self.screen, BLUE, (MAP / 2, MAP / 2), f, 4)
        pg.draw.circle(self.screen, BLUE, (MAP / 2, MAP / 2), 11)
        self.panel()
        pg.display.flip()

    def ellipse(self, rel, a, b, excess, col):
        """Outline of the points whose Tx -> point -> Rx path is ``excess`` m longer than the link."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        half = np.linalg.norm(b - a) / 2
        major = half + excess / 2
        minor = np.sqrt(max(major ** 2 - half ** 2, 1e-6))
        ang = np.arctan2(*(b - a)[::-1])
        t = np.linspace(0, 2 * np.pi, 72)
        pts = np.column_stack([major * np.cos(t), minor * np.sin(t)]) @ np.array(
            [[np.cos(ang), np.sin(ang)], [-np.sin(ang), np.cos(ang)]]) + (a + b) / 2
        self.pg.draw.lines(self.screen, col, True, self.px(rel(pts)), 1)

    def dashed(self, a, b, col):
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = int(np.linalg.norm(b - a) / 8)
        for k in range(0, n, 2):
            self.pg.draw.line(self.screen, col, a + (b - a) * k / max(n, 1), a + (b - a) * min(k + 1, n) / max(n, 1), 1)

    def panel(self):
        pg, S, o = self.pg, self.sim, self.sim.out
        c = S.csi_view()
        pg.draw.rect(self.screen, (246, 247, 249), (MAP, 0, W - MAP, H))
        if c["state"] == "starting":
            csi = ["CSI engine starting (~30 s)...", "drive meanwhile"]
        elif c["state"] == "error":
            csi = ["error: " + str(c["error"])[:34]]
        elif o["driving"]:
            csi = ["no reading: robot driving", "(stop to sense)"]
        elif c["state"] == "streaming" and c["score"] is None:
            got = c["packets"] / sim.FS
            csi = [f"collecting still CSI {min(got, 4.0):.1f}/4.0 s", "(sim clock slowed: ray tracing)"]
        elif c["state"] == "streaming":
            verdict = "PERSON moving near the link" if c["person"] else "no moving person"
            csi = [f"Human (final) {c['score']:.2f}   (CSI head)", f"3DO {c['p3']:.2f}   detector {c['det']:.2f}",
                   f"-> {verdict}", "   (updates every 0.25 s)"]
        else:
            csi = ["waiting to stand still"]
        fused = "no person" if o["status"] == "none" else f"{o['status']} ({o['source']}) {o['dist']:.2f} m"
        lines = [(f"t = {S.t:.1f} s   {'driving' if o['driving'] else 'SENSING' if c['state'] == 'streaming' else 'still'}",
                  self.big, (20, 20, 20)),
                 (f"robot (SLAM) {o['robot'][0]:.2f}, {o['robot'][1]:.2f}", self.font, (60, 60, 60)), ("", self.font, 0),
                 ("FUSED RESULT", self.big, (20, 20, 20)),
                 (fused, self.big, GREEN if o["status"] == "LoS" else RED if o["status"] == "NLoS" else GRAY)]
        if o["status"] == "NLoS":
            lines.append((f"  +-{o['spread']:.1f} m; {o['mass']:.0%} of the belief within 1 m", self.small, (90, 90, 90)))
        lines += [("", self.font, 0), ("CSI (Tx -> robot Rx)", self.big, (20, 20, 20))]
        lines += [(t, self.font, (40, 40, 40)) for t in csi]
        y = 16
        for text, font, col in lines:
            if text:
                self.screen.blit(font.render(text, True, col), (MAP + 16, y))
            y += font.get_linesize() + 2
        y = self.plot(y + 6)
        lidar = (f"LiDAR (DR-SPAAM): person, score {o['lidar_score']:.2f}" if o["status"] == "LoS"
                 else "LiDAR (DR-SPAAM): nobody visible")
        tail = [("", self.font, 0), (lidar, self.font, (40, 40, 40))]
        if self.show_truth:
            d = np.linalg.norm(o["person"] - o["robot"])
            los = sim.line_of_sight(S.win, o["robot"], o["person"])
            tail += [("TRUTH: " + ("away" if not S.present else f"{'LoS' if los else 'NLoS'}  {d:.1f} m"),
                      self.font, (40, 40, 40))]
        tail += [("", self.font, 0), ("KEYS", self.big, (20, 20, 20))]
        tail += [(k, self.small, (60, 60, 60)) for k in
                 ("W/S drive   A/D turn   (stand still = CSI on)", "P person leaves/returns   T truth",
                  "H heading-up   +/- zoom   Esc quit", "",
                  "LoS  = the LiDAR model sees the person", "NLoS = behind a wall / obstacle:",
                  "  CSI: the CSI head senses a moving person",
                  "  tracked: no sensor sees them now,",
                  "           tracker still confident",
                  "orange = where they can be (tracker)",
                  "purple ellipse = CSI link zone (0.5 m)")]
        for text, font, col in tail:
            if text:
                self.screen.blit(font.render(text, True, col), (MAP + 16, y))
            y += font.get_linesize() + 2

    def plot(self, y0, h=120):
        """Rolling plot of the CSI head's score (Human (final); 0.5 = person)."""
        pg, hist = self.pg, self.sim.csi["history"]
        x0, w = MAP + 16, W - MAP - 32
        pg.draw.rect(self.screen, (255, 255, 255), (x0, y0, w, h))
        pg.draw.rect(self.screen, (180, 185, 195), (x0, y0, w, h), 1)
        pg.draw.line(self.screen, (150, 150, 160), (x0, y0 + h / 2), (x0 + w, y0 + h / 2), 1)
        self.screen.blit(self.small.render("Human (final), last 30 s of CSI; 0.5 = person", True, (90, 90, 90)), (x0, y0 + h + 2))
        if hist:
            t_end = hist[-1][0]
            pts = [(x0 + w * (1 - (t_end - t) / 30.0), y0 + h * (1 - b)) for t, b in hist if t_end - t <= 30]
            for p0, p1 in zip(pts[:-1], pts[1:]):
                if p1[0] - p0[0] < w * 0.05:                   # no line across a driving gap
                    pg.draw.line(self.screen, (8, 127, 105), p0, p1, 2)
        return y0 + h + 20

    # ------------------------------------------------------------------ loop
    def run(self, script=None):
        pg, S = self.pg, self.sim
        clock = pg.time.Clock()
        last, acc, step_i, running = time.perf_counter(), 0.0, 0, True
        try:
            while running:
                for e in pg.event.get():
                    if e.type == pg.QUIT or (e.type == pg.KEYDOWN and e.key in (pg.K_ESCAPE, pg.K_q)):
                        running = False
                    elif e.type == pg.KEYDOWN:
                        if e.key == pg.K_p:
                            S.set_present(not S.present)
                        elif e.key == pg.K_t:
                            self.show_truth = not self.show_truth
                        elif e.key == pg.K_h:
                            self.heading_up = not self.heading_up
                        elif e.key in (pg.K_PLUS, pg.K_EQUALS, pg.K_KP_PLUS):
                            self.args.view = max(3.0, self.args.view - 1)
                        elif e.key in (pg.K_MINUS, pg.K_KP_MINUS):
                            self.args.view = min(15.0, self.args.view + 1)
                held = pg.key.get_pressed()
                S.keys = {k for k, on in (("w", held[pg.K_w] or held[pg.K_UP]), ("s", held[pg.K_s] or held[pg.K_DOWN]),
                                          ("a", held[pg.K_a] or held[pg.K_LEFT]), ("d", held[pg.K_d] or held[pg.K_RIGHT]))
                          if on}
                if script is not None:
                    if step_i >= len(script):
                        break
                    S.keys = script[step_i]
                now = time.perf_counter()
                acc += min(now - last, 0.3)
                last = now
                if S.csi["state"] == "streaming" and not (S.keys & {"w", "s", "a", "d"}):
                    if script is not None:                    # tests: wait for the stream to be available
                        before = S.t
                        while S.t - before < SCAN_DT * 0.5:
                            S._poll_worker()
                            S.step(SCAN_DT)
                            time.sleep(0.01)
                        step_i += 1
                    elif acc >= SCAN_DT:
                        before = S.t
                        S.step(acc)                           # real-time paced, limited by CSI available
                        acc = max(0.0, acc - (S.t - before))
                    else:
                        S._poll_worker()
                elif script is not None or acc >= SCAN_DT:
                    S.step(SCAN_DT)
                    acc = 0.0 if script is not None else max(0.0, acc - SCAN_DT)
                    step_i += 1
                else:
                    S._poll_worker()
                self.draw()
                clock.tick(30)
        finally:
            S.close()
        return self


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--area", default="Area_1")
    parser.add_argument("--window", type=float, nargs=4, default=(-21.6, 3.0, -8.0, 17.0))
    parser.add_argument("--tx", type=float, nargs=2, default=(-14.6, 10.2))
    parser.add_argument("--checkpoints", type=Path, default=Path("slam_out"))
    parser.add_argument("--view", type=float, default=8.0)
    parser.add_argument("--rays", type=int, default=200000)
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--no-csi-zones", action="store_true", help="the tracker ignores the CSI link-zone likelihood")
    parser.add_argument("--selftest", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    import torch

    torch.set_num_threads(2)
    win = Window(args)
    if args.selftest:                                       # drive, then stand still and let CSI stream
        while win.sim.csi["state"] == "starting":
            win.sim._poll_worker()
            time.sleep(0.2)
        t0 = time.perf_counter()
        win.run([{"w"}] * 25 + [{"a"}] * 8 + [set()] * 260)
        print(f"selftest: {time.perf_counter() - t0:.0f} s wall, sim t={win.sim.t:.1f} s, "
              f"{len(win.sim.csi['history'])} CSI decisions, last {win.sim.csi_view()['score']}, status {win.sim.out['status']}")
        out = Path("slam_out/robot_rx_pygame_selftest.png")
        win.pg.image.save(win.screen, str(out))
        win.pg.quit()
        return
    print("Window open: drive with W/A/S/D; stand still and CSI senses continuously. Esc quits.", flush=True)
    win.run()
    win.pg.quit()


if __name__ == "__main__":
    main()
