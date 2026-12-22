"""Drive the robot yourself: LiDAR SLAM + continuous CSI person sensing on an S3DIS floor plan.

One fixed ESP32 Tx on a wall, one ESP32 Rx on the robot, a person walking on their own.

    python slam/robot_rx_pygame.py
    python slam/robot_rx_pygame.py --area Area_1 --window -21.6 3 -8 17 --tx -14.6 10.2

    python slam/robot_rx_pygame.py --people 3                       # 3 people on the field (multi-person system)
    python slam/robot_rx_pygame.py --on-field 2 --come-and-go      # up to 4 people, 2 at start, they come and go
    python slam/robot_rx_pygame.py --system installed               # the earlier single-person system
    python slam/robot_rx_pygame.py --classic                       # original multi-person tracker alone
    python slam/robot_rx_pygame.py --search-model t10              # gated four-second comparison
    python slam/robot_rx_pygame.py --search-model temporal         # rolling evidence at 4, 6 and 8 seconds
    python slam/robot_rx_pygame.py --search-model mobile           # Orbit (T12, F3): history across stops (the default)
    python slam/robot_rx_pygame.py --search-model default          # original T06 search (F4); startup default is Orbit
    python slam/robot_rx_pygame.py --search-model t26              # Lunar (T26, F5): heatmap search area after 3 stops

People on the field: --people = how many can be there (1-4, default 4), --on-field = how many at start (default 1,
or --people when given). Keys 0-4 set how many are on the field (0 = nobody), R lets them come and go on their own.

Keys:  W/S or Up/Down drive   A/D or Left/Right turn   0-4 people on the field   R come and go
       P everyone leaves/returns   N one more person (1..K)
       C LiDAR condition (clear, fog, smoke, dense smoke, stress mix)   F Wi-Fi device   G look
       T truth on/off   M all models   B brightness   F9 performance   H heading-up view   +/- zoom   Esc quit
       L Transfer 05 Wi-Fi estimate on/off (only with --t5-locator; experimental)

Models (slam/person_fusion.py): a DR-SPAAM-style LiDAR network finds person candidates in every scan;
the reference-free Wi-Fi network gives P(person near the Tx -> robot link) every 0.25 s while the robot
stands still (0.4 s after you release the keys); two recurrent networks decide: the presence network
and the localization network (where and LoS / NLoS). The learned fusion head counts tracks. For a
never-seen walker the search assistant can flag activity independently and suggest three search regions.
Stop for at least four seconds of simulated time. M displays the component outputs. The panel shows every
model's output now, a 30 s plot of all of them against the truth, and the distance estimate vs truth. Ray tracing is slower
than real time, so the simulated clock runs slower while the robot senses.
"""
from __future__ import annotations

import argparse
import json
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
from rx_canvas import Chart
import kiroshi_theme as th  # noqa: E402

W, H, MAP = 1340, 840, 840
GREEN, RED, BLUE, TX_COL, GRAY = (40, 220, 140), (255, 84, 112), th.CYAN, (255, 64, 170), th.SUB
LABEL_BG = th.NIGHT                                      # background behind text drawn on the map


class Window:
    def __init__(self, args):
        import pygame
        import cv2
        cv2.setNumThreads(2)  # leave CPU time for the tracker and radio worker

        self.pg, self.args = pygame, args
        pygame.init()
        pygame.display.set_caption("Kiroshi Optics  ·  Robot Rx simulator  ·  W/A/S/D drive, stop to listen")
        self.screen = pygame.display.set_mode((W, H))
        pygame.display.set_icon(th.icon(pygame))
        self.splash, self.t0 = th.Splash(pygame, self.screen), time.monotonic()
        self.font = pygame.font.SysFont("consolas", 16)
        self.small = pygame.font.SysFont("consolas", 13)
        self.big = pygame.font.SysFont("consolas", 18, bold=True)
        self.show_truth, self.heading_up, self.detail = True, False, False
        self.show_t5 = True                                     # independent of the truth toggle
        self.huge = pygame.font.SysFont("consolas", 22, bold=True)
        self.title = pygame.font.SysFont("segoeui", 30, bold=True)
        self.subtitle = pygame.font.SysFont("segoeui", 19)
        self.caption, self.frame_no = None, 0
        self.paused=False
        args.compare_search=True
        self.show_perf = False
        self.timing = ""
        # Keep every SDL call on the main thread. Windows spawns the CSI process.
        if sys.platform=="win32" and pygame.display.get_driver()=="windows" and not args.selftest:
            self.sim = self.load_simulator(args)
        else:
            self.sim = Simulator(args, status=self.status)
        from rx_dashboard import Dashboard
        self.ui=Dashboard(self,MAP)
        self.chart = Chart(MAP)
        self.view_pose = None
        self.cached_scene = None

    def load_simulator(self,args):
        from queue import SimpleQueue, Empty
        from concurrent.futures import ThreadPoolExecutor
        messages=SimpleQueue()
        pg=self.pg
        clock=pg.time.Clock()
        closing=False
        with ThreadPoolExecutor(max_workers=1,thread_name_prefix="sim-init") as pool:
            future=pool.submit(Simulator,args,status=messages.put)
            while True:
                for event in pg.event.get():
                    if event.type==pg.QUIT or (event.type==pg.KEYDOWN and event.key==pg.K_ESCAPE):
                        closing=True
                try:
                    while True:self.status(messages.get_nowait())
                except Empty:
                    pass
                if future.done():break
                self.splash.frame(time.monotonic()-self.t0,"Closing simulator" if closing else "")
                pg.display.flip()
                clock.tick(45)
            sim=future.result()
        if closing:
            sim.close()
            pg.quit()
            raise SystemExit(0)
        return sim

    def status(self, message):
        for mode, name in th.MODEL_NAMES.items():
            message = message.replace(f"({mode} search regions)", f"({name})")
        print(message, flush=True)
        self.splash.frame(time.monotonic() - self.t0, message.rstrip(" ."))
        self.pg.display.flip()
        self.pg.event.pump()

    def intro(self, minimum=2.5, linger=1.5):
        """Animated loading screen until the radio simulation is ready. Any key or click enters once it is
        ready; otherwise it enters by itself shortly after. Esc or closing the window quits."""
        pg, S = self.pg, self.sim
        start, clock, ready_at = time.monotonic(), pg.time.Clock(), None
        while True:
            S._poll_worker()
            state = S.csi["state"]
            ready = state != "starting" and time.monotonic() - start >= minimum
            if ready and ready_at is None:
                ready_at = time.monotonic()
            for e in pg.event.get():
                if e.type == pg.QUIT or (e.type == pg.KEYDOWN and e.key == pg.K_ESCAPE):
                    S.close()
                    raise SystemExit(0)
                if ready and e.type in (pg.KEYDOWN, pg.MOUSEBUTTONDOWN):
                    return
            if ready and time.monotonic() - ready_at >= linger:
                return
            msg = ("Radio link error - LiDAR keeps working" if state == "error" else
                   "All models loaded  ·  radio link ready" if state != "starting" else
                   "Starting the radio simulation (Sionna ray tracing)")
            self.splash.frame(time.monotonic() - self.t0, msg, ready)
            pg.display.flip()
            clock.tick(40)

    # ------------------------------------------------------------------ drawing
    def px(self, rel):
        s = MAP / (2 * self.args.view)
        rel = np.atleast_2d(rel)
        return np.column_stack([MAP / 2 + rel[:, 0] * s, MAP / 2 - rel[:, 1] * s])

    def camera_pose(self, o):
        """Ease the camera between measured drive poses. Never extrapolate or alter the simulator."""
        target = np.r_[o["robot"], o["heading"]]
        now = time.monotonic()
        if self.view_pose is None or not o['driving'] or self.paused or self.args.record or self.args.selftest:
            self.view_pose = self.to_pose = target
            self.from_pose = target
            self.start_pan = now
        elif not np.array_equal(target, self.to_pose):
            self.from_pose = self.view_pose
            self.to_pose = target
            self.start_pan = now
        u = min(1., (now-self.start_pan)/SCAN_DT)
        delta = self.to_pose-self.from_pose
        delta[2] = np.arctan2(np.sin(delta[2]), np.cos(delta[2]))
        self.view_pose = self.from_pose + u*delta if u<1 else self.to_pose
        return self.view_pose

    def draw(self):
        pg, S, o = self.pg, self.sim, self.sim.out
        camera = self.camera_pose(o)
        self.ui.pointer = pg.mouse.get_pos()
        self.ui.actions = []
        self.screen.set_clip((0,0,MAP,MAP))
        # Redraw only changed geometry. The live controls, clock and eye update every frame.
        key = (*camera, self.heading_up, self.args.view, self.chart.day, self.show_t5,
               self.ui.heat, self.ui.focus, self.ui.history, self.detail, self.ui.placement, self.ui.truth(),
               S.csi_view()['state'], getattr(self.args,'search_model','default'), id(o.get('walk')), id(o.get('people')), id(o.get('funnel')))
        if self.cached_scene is None or self.cached_scene[0] is not o or key != self.cached_scene[1]:
            rel = self.draw_scene(camera)
            self.cached_scene = o, key, rel, self.screen.subsurface((0,0,MAP,MAP)).copy()
        else:
            _, _, rel, frame = self.cached_scene
            self.screen.blit(frame, (0,0))
        self.ui.map_controls(rel)
        self.screen.set_clip(None)
        self.ui.panel()
        if self.show_perf and self.timing:
            self.ui.box((16,710,427,34),th.VOID,4)
            self.ui.text(28,727,self.timing,14,th.CYAN,True)
        self.present()

    def draw_scene(self, camera):
        pg, S, o = self.pg, self.sim, self.sim.out
        robot, v = camera[:2], self.args.view
        a = np.pi / 2 - camera[2] if self.heading_up else 0.0
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        rel = lambda xy: (np.atleast_2d(xy) - robot) @ R.T
        self.screen.set_clip((0,0,MAP,MAP))
        self.chart.background(self, robot, R)
        s = MAP / (2 * v)
        world = None
        if self.ui.placement is not None and self.ui.truth():
            g = np.linspace(-v, v, 280)
            gx, gy = np.meshgrid(g, g[::-1])
            world = np.column_stack([gx.ravel(), gy.ravel()]) @ R + robot
        # Where the person can be (the localization network's heatmap) while they are reported NLoS.
        search = o.get("walk", {})
        self.ui.layers(rel,world,search)
        if self.ui.heat and not search.get("active") and any(q["status"] == "NLoS" for q in o.get("people", [])):
            b = o["belief"] / max(o["belief"].max(), 1e-12)
            self.chart.belief(self,rel,b)
            if o.get("region") is not None:
                lo = np.asarray(o["region"], float)
                corners = [lo, (lo[0] + 1, lo[1]), lo + 1, (lo[0], lo[1] + 1)]
                pg.draw.polygon(self.screen, RED, self.px(rel(corners)), 2)
        from rx_funnels import displayed, TrackColors
        if not hasattr(self,'track_colors'):self.track_colors=TrackColors()
        self.funnels=displayed(o,S.fusion,self.track_colors)
        if self.show_t5 and o.get("t5") is not None:
            self.draw_t5(rel, o["t5"])
        # CSI sensing zone while still. This overlay never changes the signal.
        cv = S.csi_view()
        link = (S.tx[:2], S.fusion.csi["rx"]) if cv["state"] == "streaming" and S.fusion.csi is not None else None
        self.chart.overlay(self, rel, search, link)
        tr = np.asarray(S.slam.trajectory[-800:], float)
        if len(tr) > 1:
            pg.draw.aalines(self.screen, (144, 245, 255), False, self.px(rel(S.slam_to_map(tr))))
        for x, y in self.px(rel(o["pts"]))[::2]:
            if 0 <= x < MAP and 0 <= y < MAP:
                self.screen.fill((200, 245, 255), (int(x), int(y), 2, 2))
        if o.get("removed_pts") is not None:                  # returns the scan cleaner network removed (smoke, ...)
            for x, y in self.px(rel(o["removed_pts"])):
                if 0 <= x < MAP and 0 <= y < MAP:
                    self.screen.fill((110, 110, 130), (int(x), int(y), 2, 2))
        if S.plan_info is not None and S.route:                # active sensing: where the robot is going
            info = S.plan_info
            self.ellipse(rel, S.tx[:2], info["stop"], 1.5, (37, 99, 235))
            sp = self.px(rel(info["stop"]))[0]
            pg.draw.circle(self.screen, (37, 99, 235), sp, 9, 3)
            self.screen.blit(self.small.render(f"checking {info['coverage']:.0%} of the orange area", True, th.CYAN,
                                               LABEL_BG), (sp[0] + 12, sp[1] - 8))
        # The LiDAR detector's most person-like shape (may be furniture: the decision networks judge it).
        self.ui.annotations = []
        bc = S.fusion.best_candidate
        if bc is not None and o["lidar_score"] is not None and o["lidar_score"] >= 0.3:
            cx, cy = self.px(rel(bc))[0]
            if 0 <= cx < MAP and 0 <= cy < MAP:
                for d in ((-7, -7, 7, 7), (-7, 7, 7, -7)):
                    pg.draw.line(self.screen, self.C_LIDAR, (cx + d[0], cy + d[1]), (cx + d[2], cy + d[3]), 3)
                if self.detail:
                    self.ui.annotations.append(((cx,cy),f"LiDAR shape   {o['lidar_score']:.0%}",self.C_LIDAR))
        for index,q in enumerate(o.get("people", [])):
            if search.get("active"):
                continue  # never draw a precise track over an uncertain search region
            ep = self.px(rel(q["xy"]))[0]
            col = GREEN if q["status"] == "LoS" else RED
            if len(self.funnels)>1:col=self.funnels[index]['color']
            pg.draw.aaline(self.screen, col, (MAP / 2, MAP / 2), ep)
            self.ui.marker(ep, col, "track")
            unc = "" if q["status"] == "LoS" or o.get("spread") is None else f" +-{o['spread']:.1f}"
            tag = f"Track {self.funnels[index]['track']}" if len(self.funnels)>1 else "Estimate"
            status = "visible" if q['status']=="LoS" else "hidden"
            self.ui.annotations.append((ep,f"{tag}   ·   {status}   ·   {q['dist']:.1f}{unc} m",col))
        if search.get("active"):
            self.draw_search(rel, search)
        self.ui.robot_icon(camera[2]+a)
        return rel

    def present(self):
        pg = self.pg
        if self.caption is not None:                       # demo: what this moment shows
            head, line = self.caption
            band = pg.Surface((MAP, 78), pg.SRCALPHA)
            band.fill((*th.VOID, 225))
            self.screen.blit(band, (0, 0))
            pg.draw.line(self.screen, th.MAGENTA, (0, 78), (MAP, 78), 3)
            self.screen.blit(self.title.render(head, True, th.TEXT), (16, 6))
            self.screen.blit(self.subtitle.render(line, True, th.SUB), (18, 46))
        pg.display.flip()
        rec = getattr(self.args, "record", None)
        if rec is not None:
            self.frame_no += 1
            if self.frame_no % 2 == 0:
                Path(rec).mkdir(parents=True, exist_ok=True)
                pg.image.save(self.screen, str(Path(rec) / f"frame_{self.frame_no // 2:05d}.png"))

    def draw_search(self, rel, search):
        """Describe three alternatives for one potential target."""
        basis = "Wi-Fi ranked" if search["ranked"] else "Track + scan" if self.sim.out["people"] else "Scan ranked"
        if "trust" in search:
            basis = th.MODEL_NAMES[search["policy"]]
            if self.sim.out["people"] and not search.get('sectors'):
                basis += " + track"
            basis += f"    ·    Wi-Fi weight {search['trust']:.0%}"
        self.ui.box((16,790,808,36),'#10162B',4)
        self.ui.text(32,808,'Search order   1 → 2 → 3     ·     2 m radius',15,'#FFF2FA',True)
        self.ui.text(806,808,basis,15,'#FFB1DB',True,'right')

    def draw_t5(self, rel, t5):
        """Transfer 05 temporal Wi-Fi estimate (experimental): three 2 m search circles shaded by the learned
        probability, the first choice in bold, and the listen count / none-of-three probability / age."""
        pg = self.pg
        s = MAP / (2 * self.args.view)
        if t5.get("state") != "estimate":
            msg = f"Scout Wi-Fi: {t5.get('message', '')}" + (f"  listening {t5['listening']}/1000" if t5.get("listening") is not None else "")
            self.screen.blit(self.small.render(msg, True, th.VIOLET, th.VOID), (8, MAP - 40))
            return
        surf = pg.Surface((MAP, MAP), pg.SRCALPHA)
        for xy, p in zip(t5["proposals"], t5["prob"]):
            c = self.px(rel(xy))[0]
            pg.draw.circle(surf, (79, 70, 229, int(25 + 120 * p)), c, int(2.0 * s))
            pg.draw.circle(surf, (67, 56, 202, 200), c, int(2.0 * s), 1)
        c = self.px(rel(t5["first"]))[0]
        pg.draw.circle(surf, (49, 46, 129, 255), c, int(2.0 * s), 3)
        pg.draw.circle(surf, (49, 46, 129, 255), c, 5)
        self.screen.blit(surf, (0, 0))
        stale = t5["age"] > 15
        msg = (f"Scout Wi-Fi estimate ({t5['listens']} listen{'s' if t5['listens'] > 1 else ''}, p(first)={max(t5['prob']):.2f}, "
               f"p(none of 3)={t5['p_none']:.2f}, {t5['age']:.0f} s old{' - person may have moved' if stale else ''}) EXPERIMENTAL")
        self.screen.blit(self.small.render(msg, True, th.VIOLET, th.VOID), (8, MAP - 40))

    @staticmethod
    def ellipse_pts(a, b, excess):
        """Points whose Tx -> point -> Rx path is ``excess`` m longer than the link (map coordinates)."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        half = np.linalg.norm(b - a) / 2
        major = half + excess / 2
        minor = np.sqrt(max(major ** 2 - half ** 2, 1e-6))
        ang = np.arctan2(*(b - a)[::-1])
        t = np.linspace(0, 2 * np.pi, 180)
        return np.column_stack([major * np.cos(t), minor * np.sin(t)]) @ np.array(
            [[np.cos(ang), np.sin(ang)], [-np.sin(ang), np.cos(ang)]]) + (a + b) / 2

    def ellipse(self, rel, a, b, excess, col):
        self.pg.draw.lines(self.screen, col, True, self.px(rel(self.ellipse_pts(a, b, excess))), 1)

    # Measured Wi-Fi catch rate by detour (models/active_sensing_study.py on 6,922 validation windows):
    # how often the Wi-Fi network says "someone" when a person is that far off the link. Drawing only.
    RING_EDGES = (0.5, 3.0, 5.0)

    def ring_rates(self):
        if getattr(self, "_ring_rates", None) is None:
            try:
                c = json.loads(Path("slam_out/active_sensing_study.json").read_text())["curve"]
                e, r = np.asarray(c["edges"]), np.asarray(c["rate"])
            except (OSError, KeyError, ValueError):
                e = np.array([0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 1e9])
                r = np.array([0.81, 0.72, 0.63, 0.64, 0.66, 0.59, 0.48, 0.30])
            lo, out = 0.0, []
            for hi in self.RING_EDGES:                       # mean rate of the bins inside each band
                out.append(float(r[(e[:-1] >= lo) & (e[:-1] < hi)].mean()))
                lo = hi
            self._ring_rates = out
        return self._ring_rates

    # Colours shared by the bars and the plots
    C_VOTE, C_PRES, C_LOC = (56, 230, 180), (45, 212, 191), (77, 141, 255)
    C_WIFI, C_LIDAR, C_TRUE, C_VIS = (168, 92, 255), (255, 150, 60), (235, 238, 250), (40, 220, 140)
    STATUS_COL = {"none": (62, 70, 100), "LoS": GREEN, "NLoS": RED}
    WORD = {"none": "nobody", "LoS": "visible", "NLoS": "hidden"}
    SPAN = 30.0                                             # seconds shown in the plots

    def panel(self):
        pg, S, o = self.pg, self.sim, self.sim.out
        c = S.csi_view()
        pg.draw.rect(self.screen, th.NIGHT, (MAP, 0, W - MAP, H))
        x, y = MAP + 16, 12
        mode = ("Driving" if o["driving"] else
                "Listening" if c["state"] == "streaming" else "Stopped")
        assistant = getattr(S, "walk_assist", None)
        if assistant is not None:
            mode += "  /  " + th.MODEL_NAMES[assistant.mode]
        y = self.text(f"t = {S.t:.0f} s   {mode}", self.font, th.SUB, x, y)
        if getattr(S, "listen_hint", False) and o["driving"] and S.keys:
            y = self.text("Tip: stop ~6 s every few metres so the Wi-Fi can listen", self.small, th.AMBER, x, y)
        if S.device is not None:
            y = self.text(f"Device running near the link: {S.device['kind']} ({S.device['f0']:.1f} Hz)  - F to change",
                          self.small, th.AMBER, x, y)
        from robot_rx_interactive import COND_WORD
        cline = f"LiDAR: {COND_WORD[o['cond']]}  - C to change"
        if S.multi:
            cline += f"; cleaner removed {o.get('scan_removed', 0):.0%} of returns"
        y = self.text(cline, self.small, th.VIOLET if o["cond"] != "clear" else th.SUB, x, y)
        pline = "Truth hidden   |   T to reveal   |   M for model detail"
        if self.show_truth:
            pline = (f"People on field: {S.on_field()} (set {S.active} of {S.K}, keys 0-{S.K})  "
                     f"come and go: {'on' if S.come_and_go else 'off'} (R)" + ("  - all away (P)" if not S.present else ""))
        y = self.text(pline, self.small, th.MINT, x, y)
        # ---------------------------------------------------------------- 1. the answer
        y = self.text("ANSWER", self.big, th.TEXT, x, y + 8)
        if S.multi:
            ppl = o.get("people", [])
            if o.get("walk", {}).get("active"):
                msg = "Hidden track - search area" if ppl else "Activity - no confirmed track"
                y = self.text(msg, self.huge, th.MAGENTA, x, y)
                y = self.text("Broad search only. Circle centres may be obstructed.", self.small, GRAY, x, y)
            elif not ppl:
                message = "No detection" if getattr(assistant, "experimental", None) is not None else "No person"
                y = self.text(message, self.huge, GRAY, x, y)
            else:
                v = sum(q["status"] == "LoS" for q in ppl)
                y = self.text(f"{len(ppl)} {'person' if len(ppl) == 1 else 'people'}: {v} visible, {len(ppl) - v} hidden",
                              self.huge, GREEN if v == len(ppl) else RED, x, y)
                y = self.text("   ".join(f"human {'visible' if q['status'] == 'LoS' else 'hidden'} {q['dist']:.1f} m"
                                         for q in ppl[:4]), self.small, th.SUB, x, y)
            if self.show_truth:
                tp = o.get("people_truth", [])
                tv = sum(q["status"] == "LoS" for q in tp)
                y = self.text(f"Truth: {len(tp)} {'person' if len(tp) == 1 else 'people'} ({tv} visible, {len(tp) - tv} hidden)",
                              self.font, th.TEXT, x, y + 2)
        elif o["status"] == "none":
            y = self.text("No person", self.huge, GRAY, x, y)
        else:
            col = GREEN if o["status"] == "LoS" else RED
            word = "Person - visible" if o["status"] == "LoS" else "Person - hidden"
            y = self.text(f"{word}, {o['dist']:.1f} m away", self.huge, col, x, y)
            if o["status"] == "NLoS":
                where = (f"position known to +-{o['spread']:.1f} m" if o["spread"] < 1.5 else
                         f"position uncertain (+-{o['spread']:.0f} m): somewhere in the orange area")
                y = self.text(where, self.small, th.SUB, x, y)
        if self.show_truth and not S.multi:
            t = o["truth"]
            truth = "nobody there" if t == "none" else f"person {self.WORD[t]}, {o['true_dist']:.1f} m away"
            y = self.text(f"Truth: {truth}", self.font, th.TEXT, x, y + 2)
        # ---------------------------------------------------------------- 2. what the AI models say
        y = self.text("WHAT THE AI MODELS SAY NOW", self.big, th.TEXT, x, y + 12)
        wifi = c["score"] if c["state"] == "streaming" else None
        thr = S.fusion.threshold
        bars = [("LiDAR: best person-like shape", o["lidar_score"], S.fusion.lidar_model.threshold, self.C_LIDAR,
                 "LiDAR detector"),
                ("Wi-Fi senses someone", wifi, c["threshold"], self.C_WIFI,
                 "Wi-Fi network" if c["state"] == "streaming" else "off while driving")]
        if self.detail:
            bars += [("Presence net: someone", o["p_presence_net"], None, self.C_PRES, "presence network"),
                     ("Localization peak strength", o["p_localization_net"], None, self.C_LOC, "localization network")]
        walk = o.get("walk")
        if walk:
            if walk["blocked"]:
                y = self.text("Interference suspected. Extra walking alert paused.", self.small, th.AMBER, x, y)
            label_fused = "Temporal walking activity" if walk.get("policy") == "temporal" else "Walking / fused evidence"
            for key, label in (("wifi", "Walking / Wi-Fi only"), ("fusion", label_fused)):
                if key=='fusion' and walk.get('policy') in ('mobile','t10'):continue
                chosen = walk["head"] == key
                if chosen or self.detail:
                    bars.append((label, walk[key], walk["threshold"] if chosen else None, th.MAGENTA, ""))
        elif assistant is not None and c["state"] == "streaming":
            hint = f"Walking check   {min(c['packets'], 400)} / 400 packets"
            if assistant.interference is not None and assistant.interference >= assistant.guard_threshold:
                hint = "Interference suspected. Walking search paused."
            y = self.text(hint, self.small, GRAY, x, y)
        bars += [("Tracker: someone there", o["p_person"], thr, self.C_VOTE,
                  "fusion network" if S.multi else "vote of presence + localization nets"),
                 ("DECISION: visible to LiDAR", o["p_visible"] if o["status"] != "none" else None, 0.5, self.C_VIS,
                  "localization network")]
        for label, value, need, col, source in bars:
            y = self.bar(x, y, label, value, need, col, source)
            if label.startswith("Wi-Fi") and c.get("bands"):
                y = self.bands_line(x, y, c["bands"])
        # ---------------------------------------------------------------- 3. history
        y = self.detection_plot(x, y + 10)
        y = self.distance_plot(x, y + 4)
        for line in ("W/S drive  A/D turn  0-4 people  R come/go  P all away  C LiDAR",
                     "F device  G look  T truth  M models  H heading-up  +/- zoom  Esc",
                     "Numbered circles are alternatives. Amber shows search spread.",
                     "Dashed sector = tracker memory. Orange x = LiDAR candidate.",
                     "Purple link contours show where Wi-Fi tends to sense motion."):
            y = self.text(line, self.small, th.SUB, x, y)

    def bands_line(self, x, y, bands):
        """Wi-Fi energy by frequency band (Butterworth band-pass bank), relative to the window's noise:
        people move at 0.3-12 Hz, motors and fans add a line at 15-45 Hz."""
        person = bands["slow body"] + bands["gait"] + bands["body"]
        machine = bands["motor"]
        top = max(person, machine, 1.0)
        for label, v, col in (("  people band 0.3-12 Hz", person, th.BLUE), ("  machine band 15-45 Hz", machine,
                                                                                     th.DIM)):
            self.screen.blit(self.small.render(label, True, th.SUB), (x, y))
            self.pg.draw.rect(self.screen, th.CARD, (x + 222, y + 3, 140, 9))
            self.pg.draw.rect(self.screen, col, (x + 222, y + 3, int(140 * min(v / top, 1)), 9))
            self.pg.draw.rect(self.screen, th.EDGE, (x + 222, y + 3, 140, 9), 1)
            self.screen.blit(self.small.render(f"{v:.2f}", True, th.SUB), (x + 370, y))
            y += 15
        return y + 4

    def text(self, s, font, col, x, y):
        self.screen.blit(font.render(s, True, col), (x, y))
        return y + font.get_linesize() + 2

    def bar(self, x, y, label, value, need, col, source):
        """One labelled 0-100% bar; a black tick marks the level the model needs to say 'yes'."""
        pg, bx, bw, bh = self.pg, x + 222, 140, 14
        self.screen.blit(self.small.render(label, True, th.TEXT), (x, y + 1))
        pg.draw.rect(self.screen, th.CARD, (bx, y + 2, bw, bh))
        if value is None:
            self.screen.blit(self.small.render("-", True, th.DIM), (bx + 4, y + 1))
            txt = source if source.startswith("off") else ""
        else:
            pg.draw.rect(self.screen, col, (bx, y + 2, int(bw * min(max(value, 0), 1)), bh))
            txt = f"{value:.0%}"
        if need is not None:
            pg.draw.line(self.screen, th.TEXT, (bx + bw * need, y), (bx + bw * need, y + bh + 4), 2)
        pg.draw.rect(self.screen, th.EDGE, (bx, y + 2, bw, bh), 1)
        self.screen.blit(self.small.render(txt, True, th.TEXT), (bx + bw + 8, y + 1))
        return y + bh + 8

    def _px(self, x0, w, t):
        return x0 + w * (1 - (self.sim.t - t) / self.SPAN)

    def _lines(self, pts, col, width):
        """Polyline that breaks across gaps (no data) longer than 1.5 s."""
        for (t0, p0), (t1, p1) in zip(pts[:-1], pts[1:]):
            if t1 - t0 <= 1.5:
                self.pg.draw.line(self.screen, col, p0, p1, width)

    def detection_plot(self, x0, y0, h=95):
        """Last 30 s: the AI decision 'someone there' against its threshold, then two strips: what the
        system said (nobody / visible / hidden) and the truth. M adds every model's line."""
        pg, w = self.pg, W - MAP - 60
        y0 = self.text("LAST 30 SECONDS", self.big, th.TEXT, x0, y0)
        px = x0 + 34
        pg.draw.rect(self.screen, th.CARD, (px, y0, w, h))
        pg.draw.rect(self.screen, th.EDGE, (px, y0, w, h), 1)
        for v in (0.0, 0.5, 1.0):
            self.screen.blit(self.small.render(f"{v:.0%}", True, th.DIM), (x0 - 4, y0 + h * (1 - v) - 7))
        thr = self.sim.fusion.threshold
        yth = y0 + h * (1 - thr)
        for k in range(0, w, 10):
            pg.draw.line(self.screen, th.DIM, (px + k, yth), (px + min(k + 5, w), yth), 1)
        hist = [r for r in self.sim.history if 0 <= self.sim.t - r["t"] <= self.SPAN]
        series = [("vote", self.C_VOTE, 3)]
        if self.detail:
            series = [("lidar", self.C_LIDAR, 1), ("wifi", self.C_WIFI, 1), ("presence", self.C_PRES, 1),
                      ("localization", self.C_LOC, 1)] + series
        for key, col, width in series:
            pts = [(r["t"], (self._px(px, w, r["t"]), y0 + h * (1 - r[key]))) for r in hist if r[key] is not None]
            self._lines(pts, col, width)
        lab = self.small.render("Green = tracker presence score. Search alerts are separate.", True, th.SUB)
        self.screen.blit(lab, (px, y0 + h + 2))
        y = y0 + h + 20
        for label, key in (("track", "status"), ("truth", "truth")):
            if key == "truth" and not self.show_truth:
                continue
            self.screen.blit(self.small.render(label, True, th.SUB), (x0, y - 1))
            for a, b in zip(hist[:-1], hist[1:]):
                xa, xb = self._px(px, w, a["t"]), self._px(px, w, b["t"])
                if b["t"] - a["t"] <= 1.5:
                    pg.draw.rect(self.screen, self.STATUS_COL[a[key]], (xa, y, max(1, xb - xa + 1), 12))
            y += 15
        lx = px
        for key in ("none", "LoS", "NLoS"):
            pg.draw.rect(self.screen, self.STATUS_COL[key], (lx, y + 3, 12, 9))
            self.screen.blit(self.small.render(self.WORD[key], True, th.SUB), (lx + 15, y))
            lx += 78
        agree = [a["status"] == a["truth"] for a in hist]
        if agree and self.show_truth:
            self.screen.blit(self.small.render(f"right {np.mean(agree):.0%} of the time", True, th.TEXT), (lx + 6, y))
        return y + 18

    def distance_plot(self, x0, y0, h=70, top=10.0):
        """Last 30 s: distance robot -> person, the system's estimate and the truth."""
        pg, w = self.pg, W - MAP - 60
        y0 = self.text("DISTANCE TO THE PERSON", self.big, th.TEXT, x0, y0)
        px = x0 + 34
        pg.draw.rect(self.screen, th.CARD, (px, y0, w, h))
        pg.draw.rect(self.screen, th.EDGE, (px, y0, w, h), 1)
        for v in (0, 5, 10):
            self.screen.blit(self.small.render(f"{v:d} m", True, th.DIM), (x0 - 4, y0 + h * (1 - v / top) - 7))
        hist = [r for r in self.sim.history if 0 <= self.sim.t - r["t"] <= self.SPAN]
        yv = lambda d: y0 + h * (1 - min(d, top) / top)
        if self.show_truth:
            pts = [(r["t"], (self._px(px, w, r["t"]), yv(r["true_dist"]))) for r in hist if r["true_dist"] is not None]
            self._lines(pts, self.C_TRUE, 1)
        for a, b in zip(hist[:-1], hist[1:]):
            if a["dist"] is not None and b["dist"] is not None and b["t"] - a["t"] <= 1.5:
                pg.draw.line(self.screen, self.STATUS_COL[a["status"]], (self._px(px, w, a["t"]), yv(a["dist"])),
                             (self._px(px, w, b["t"]), yv(b["dist"])), 3)
        self.screen.blit(self.small.render(("White = truth. " if self.show_truth else "") + "Track distance (green visible, red hidden)",
                                           True, th.SUB), (px, y0 + h + 2))
        return y0 + h + 22

    # ------------------------------------------------------------------ loop
    def run(self, script=None):
        pg, S = self.pg, self.sim
        NUM_KEYS = {getattr(pg, f"K_{d}"): d for d in range(5)}
        NUM_KEYS.update({getattr(pg, f"K_KP{d}"): d for d in range(5)})
        clock = pg.time.Clock()
        last, acc, step_i, running = time.perf_counter(), 0.0, 0, True
        sampled, sim_time, frames = last, S.t, 0
        draw_cost = step_cost = 0.
        from rx_pipeline import ScanPipeline, snapshot
        # Offline scripts and recordings keep their deterministic blocking cadence.
        worker = ScanPipeline(S) if script is None and self.args.record is None else None
        pending = []
        try:
            while running:
                now = time.perf_counter()
                events = pg.event.get()
                if worker and worker.job is not None:
                    if not worker.job.done():
                        # SDL stays responsive. Apply edits in order on a scan boundary.
                        if any(e.type==pg.QUIT or (e.type==pg.KEYDOWN and e.key in (pg.K_ESCAPE,pg.K_q)) for e in events):
                            break
                        pending.extend(e for e in events if e.type in (pg.KEYDOWN,pg.MOUSEBUTTONDOWN))
                        self.sim = self.ui.s = worker.view
                        self.draw()
                        frames += 1
                        draw_cost += time.perf_counter()-now
                        clock.tick(60)
                        continue
                    elapsed, busy = worker.collect()
                    self.sim = self.ui.s = S
                    step_cost += busy
                    acc = max(0.,acc-elapsed)
                events, pending = pending+events, []
                for e in events:
                    if e.type == pg.QUIT or (e.type == pg.KEYDOWN and e.key in (pg.K_ESCAPE, pg.K_q)):
                        running = False
                    elif e.type == pg.MOUSEBUTTONDOWN:
                        self.ui.click(e.pos,e.button)
                    elif e.type == pg.KEYDOWN:
                        if e.key in (pg.K_F1,pg.K_F2,pg.K_F3,pg.K_F4,pg.K_F5):
                            self.ui.select({pg.K_F1:'t10',pg.K_F2:'temporal',pg.K_F3:'mobile',pg.K_F4:'default',pg.K_F5:'t26'}[e.key])
                        elif e.key==pg.K_v:
                            self.ui.action('show')
                        elif e.key==pg.K_SPACE and script is None and not self.args.demo:
                            self.paused=not self.paused
                            if self.paused:
                                S.keys=set()
                        elif e.key==pg.K_m and not self.ui.presentation:
                            self.detail=not self.detail
                            self.ui.page='Signals' if self.detail else 'Decisions'
                            self.ui.placement=None
                        elif e.key==pg.K_t and not self.ui.presentation:
                            self.ui.action('truth')
                        if e.key == pg.K_p:
                            S.set_present(not S.present)
                        elif e.key == pg.K_n:
                            S.next_people()
                        elif e.key in NUM_KEYS:
                            S.set_people(NUM_KEYS[e.key])
                        elif e.key == pg.K_r:
                            S.toggle_come_and_go()
                        elif e.key == pg.K_c:
                            S.next_condition()
                        elif e.key == pg.K_f:
                            S.next_device()
                        elif e.key == pg.K_g:
                            S.look()
                        elif e.key == pg.K_l:
                            self.show_t5 = not self.show_t5
                        elif e.key == pg.K_F9:
                            self.show_perf = not self.show_perf
                        elif e.key == pg.K_b:
                            self.ui.action('brightness')
                        elif e.key == pg.K_h:
                            self.heading_up = not self.heading_up
                        elif e.key in (pg.K_PLUS, pg.K_EQUALS, pg.K_KP_PLUS):
                            self.args.view = max(3.0, self.args.view - 1)
                        elif e.key in (pg.K_MINUS, pg.K_KP_MINUS):
                            self.args.view = min(15.0, self.args.view + 1)
                        if e.key in NUM_KEYS or e.key in (pg.K_p,pg.K_n,pg.K_r):
                            S.scene_changed()
                            self.paused=False
                            self.ui.placement=None
                if not running:
                    break
                if worker and any(e.type in (pg.KEYDOWN,pg.MOUSEBUTTONDOWN) for e in events):
                    worker.view = snapshot(S)
                if self.paused:
                    # Backpressure the worker instead of accumulating an unbounded queue.
                    self.draw()
                    last=time.perf_counter()
                    clock.tick(20)
                    continue
                held = pg.key.get_pressed()
                S.keys = {k for k, on in (("w", held[pg.K_w] or held[pg.K_UP]), ("s", held[pg.K_s] or held[pg.K_DOWN]),
                                          ("a", held[pg.K_a] or held[pg.K_LEFT]), ("d", held[pg.K_d] or held[pg.K_RIGHT]))
                          if on}
                if script is not None:
                    if step_i >= len(script):
                        break
                    S.keys = script[step_i]
                if getattr(self.args, "demo", False):          # scripted presentation story
                    import demo_scenario as demo
                    S.keys = set()
                    start_t, target, cap = demo.phase_at(S.t)
                    if start_t != getattr(self, "_demo_step", None):
                        self._demo_step = start_t
                        S.route = [np.asarray(target, float)] if target is not None else None
                    S.set_condition(demo.condition_at(S.t))
                    self.caption = demo.CAPTIONS[cap]
                    if S.t >= demo.END:
                        self.caption = ("End of the demo", "Esc to close.  Every decision about people was made by trained AI models.")
                        self.draw()
                        clock.tick(10)
                        self._end_frames = getattr(self, "_end_frames", 0) + 1
                        if getattr(self.args, "record", None) is not None and self._end_frames > 40:
                            break                                   # recording: close after the end screen
                        continue
                now = time.perf_counter()
                # A stalled radio must not build up a burst of robot motion or
                # advance past several scans when the next packet batch arrives.
                acc = min(acc + (now - last), 2 * SCAN_DT)
                last = now
                if worker:
                    if acc >= SCAN_DT:
                        self.sim = self.ui.s = worker.view
                        worker.submit(SCAN_DT)
                    else:
                        S._poll_worker()
                        # Reuse the worker's snapshot of the exact SLAM image.
                        # Packet polling may update link readiness between scans.
                        worker.view.csi = S.csi.copy()
                        worker.view.fusion.csi = None if S.fusion.csi is None else S.fusion.csi.copy()
                        self.sim = self.ui.s = worker.view
                elif S.csi["state"] == "streaming" and not (S.keys & {"w", "s", "a", "d"}):
                    if script is not None:                    # tests: wait for the stream to be available
                        before = S.t
                        while S.t - before < SCAN_DT * 0.5:
                            S._poll_worker()
                            S.step(SCAN_DT)
                            time.sleep(0.01)
                        step_i += 1
                    elif acc >= SCAN_DT:
                        before = S.t
                        S.step(min(acc, SCAN_DT))                           # real-time paced, limited by CSI available
                        acc = max(0.0, acc - (S.t - before))
                    else:
                        S._poll_worker()
                elif script is not None or acc >= SCAN_DT:
                    S.step(SCAN_DT)
                    acc = 0.0 if script is not None else max(0.0, acc - SCAN_DT)
                    step_i += 1
                else:
                    S._poll_worker()
                t_draw = time.perf_counter()
                self.draw()
                frames += 1
                if worker and worker.job is None:
                    self.sim = self.ui.s = S
                if not worker:step_cost += t_draw-now
                draw_cost += time.perf_counter()-t_draw
                elapsed = t_draw-sampled
                if elapsed >= 1:
                    self.timing = (f"{frames/elapsed:.0f} FPS    ·    Sim {(self.sim.t-sim_time)/elapsed:.2f}×    ·    "
                                   f"Draw {1000*draw_cost/frames:.1f} ms    ·    Sensors {100*step_cost/elapsed:.0f}%")
                    sampled, sim_time, frames = t_draw, self.sim.t, 0
                    draw_cost = step_cost = 0.
                clock.tick(30 if self.args.record is not None else 60)
        finally:
            try:
                if worker:worker.close()
            finally:
                self.sim = self.ui.s = S
                S.close()
        return self


# Tested window and transmitter per S3DIS area (the ones the simulated missions use)
AREA_DEFAULTS = {
    "Area_1": ((-21.6, 3.0, -8.0, 17.0), (-14.6, 10.2)),
    "Area_2": ((7.7, -6.5, 21.7, 7.5), (19.6, -2.5)),
    "Area_3": ((2.4, -10.3, 16.4, 3.7), (14.6, -0.6)),
    "Area_4": ((0.3, -0.9, 14.3, 13.1), (1.8, 10.8)),
    "Area_5": ((-11.0, -23.3, 2.6, -10.0), (-4.2, -16.7)),
    "Area_6": ((-21.1, -2.4, -7.5, 11.6), (-14.3, 4.6)),
}


def main():
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.user32.SetProcessDPIAware()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--area", default="Area_1")
    parser.add_argument("--window", type=float, nargs=4, default=None,
                        help="x0 y0 x1 y1 of the part of the building (default: a tested window of that area)")
    parser.add_argument("--tx", type=float, nargs=2, default=None, help="transmitter x y (default: one for that window)")
    parser.add_argument("--checkpoints", type=Path, default=Path("slam_out"))
    parser.add_argument("--view", type=float, default=8.0)
    parser.add_argument("--rays", type=int, default=200000)
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--people", type=int, default=None,
                        help="how many people can be on the field (1-4, default 4): their walks are made at start")
    parser.add_argument("--on-field", type=int, default=None,
                        help="how many of them are on the field at start (0..people; default: --people if given, else 1)")
    parser.add_argument("--come-and-go", action="store_true",
                        help="people enter and leave on their own schedule (in the area 25-120 s, away 15-80 s); key R")
    parser.add_argument("--system", choices=("multi", "installed"), default="multi",
                        help="multi: scan cleaner + multi-person networks (default when trained); installed: earlier system")
    parser.add_argument("--csi", type=Path, default=None, help="Wi-Fi network checkpoint (default: the installed one)")
    parser.add_argument("--classic", dest="walk_assist", action="store_false",
                        help="Use the original tracker without the stationary walking assistant")
    parser.add_argument("--search-model", choices=("default","t10","temporal","mobile","t26"), default=None,
                        help="Hidden walker search (default: mobile = Orbit, F3, history across up to three stops; "
                             "t26 = Lunar, F5; 'default' is the original T06 search, F4).")
    parser.add_argument("--condition", choices=("clear", "fog_light", "smoke_medium", "smoke_dense", "stress"), default="clear")
    parser.add_argument("--selftest", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--demo", action="store_true", help="the scripted presentation story (slam/demo_scenario.py)")
    parser.add_argument("--record", type=Path, default=None, help="save every 2nd frame as PNG into this folder")
    parser.add_argument("--t5-locator", action="store_true",
                        help="opt-in: Transfer 05 temporal Wi-Fi locator (experimental; one hidden person; key L)")
    args = parser.parse_args()
    comparable = args.walk_assist and not args.t5_locator and args.system == "multi"
    if args.search_model is None:                          # Orbit (T12, F3) at startup; original search where it cannot run
        args.search_model = "mobile" if comparable else "default"
    if args.search_model != "default" and not comparable:
        parser.error("Search model comparison needs the multi system without --classic or --t5-locator")
    if args.window is None or args.tx is None:            # per-building defaults (the windows the missions use)
        win_d, tx_d = AREA_DEFAULTS.get(args.area, (None, None))
        if win_d is None:                                  # any other building: all of it, Tx in the middle
            import numpy as _np
            from simulation import s3dis_robot_mission as _sm
            d = _np.load(_sm.AREA_DIR / f"{args.area}.npz")
            lo = _np.asarray(d["origin"], float)
            hi = lo + _np.array(d["occ"].shape[::-1]) * float(d["res"])
            win_d, tx_d = [*lo, *hi], list((lo + hi) / 2)
        args.window = list(args.window) if args.window is not None else list(win_d)
        args.tx = list(args.tx) if args.tx is not None else list(tx_d)
    if args.demo:                                           # fixed building, people and robot story
        import demo_scenario as demo
        args.area, args.window, args.tx = demo.AREA, list(demo.WINDOW), list(demo.TX)
        args.walks, args.schedules = demo.build()
        args.people = args.on_field = len(args.walks)
        args.come_and_go = True
    if args.on_field is None:
        args.on_field = args.people if args.people is not None else 1
    args.people = min(4, max(1, args.people if args.people is not None else 4, args.on_field))
    args.on_field = min(args.people, max(0, args.on_field))
    import torch

    torch.set_num_threads(2)
    win = Window(args)
    while win.sim.cond_name != args.condition:
        win.sim.next_condition()
    if not args.selftest and args.record is None:          # animated Kiroshi loading screen until the radio is ready
        win.intro()
    if args.demo:                                           # start the story only when the radio simulation is ready
        while win.sim.csi["state"] == "starting":
            win.sim._poll_worker()
            win.status("Preparing the radio simulation (Sionna) ...")
            time.sleep(0.2)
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
