"""Persistent GPU budget ledger and guard for GPU-A (hard cap 40 GPU minutes, all processes, failures included).

Every GPU process: `with Budget("tag", est_s) as b:` ... `b.check(next_cost_s)` before each unit of work.
- start: refuses if used + est > cap; writes a 'start' record and a heartbeat file;
- heartbeat every check(); a process that crashes leaves an unmatched start: it is charged up to its last
  heartbeat + 60 s on the next start (conservative);
- exit (normal or exception): writes an 'end' record with the wall time. Wall time of the whole process is charged.
"""
import atexit
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LEDGER = ROOT / "slam_out/v6_next/GPU_A_LEDGER.jsonl"
HEART = ROOT / "slam_out/v6_next/.gpu_a_heartbeat.json"
CAP_S = 40 * 60.0
PHASE_CAP_S = None          # optional stricter cumulative cap for the current phase (set by the caller)


def _records():
    return [json.loads(l) for l in LEDGER.read_text().splitlines() if l.strip()] if LEDGER.is_file() else []


def used_s():
    R = _records()
    ended = {r["id"] for r in R if r["kind"] == "end"}
    s = sum(r["seconds"] for r in R if r["kind"] in ("end", "crash_charge"))
    hb = json.loads(HEART.read_text()) if HEART.is_file() else {}
    for r in R:
        if r["kind"] == "start" and r["id"] not in ended and not any(x["kind"] == "crash_charge" and x["id"] == r["id"] for x in R):
            if hb.get("id") == r["id"]:
                s += hb["t"] - r["t"] + 60
            else:
                s += 60
    return s


class BudgetExceeded(RuntimeError):
    pass


class Budget:
    def __init__(self, tag, est_s):
        self.tag, self.est = tag, est_s

    def __enter__(self):
        LEDGER.parent.mkdir(parents=True, exist_ok=True)
        R = _records()
        ended = {r["id"] for r in R if r["kind"] == "end"}
        hb = json.loads(HEART.read_text()) if HEART.is_file() else {}
        with open(LEDGER, "a") as f:                           # charge earlier crashes explicitly, once
            for r in R:
                if r["kind"] == "start" and r["id"] not in ended and not any(x["kind"] == "crash_charge" and x["id"] == r["id"] for x in R):
                    sec = (hb["t"] - r["t"] + 60) if hb.get("id") == r["id"] else 60
                    f.write(json.dumps(dict(kind="crash_charge", id=r["id"], tag=r["tag"], seconds=round(sec, 1))) + "\n")
        u = used_s()
        cap = min(CAP_S, PHASE_CAP_S or CAP_S)
        self.cap = cap
        if u + self.est > cap:
            raise BudgetExceeded(f"refused {self.tag}: used {u:.0f} s + estimate {self.est:.0f} s > cap {cap:.0f} s")
        self.id, self.t0, self.used0 = f"{int(time.time() * 1000)}", time.time(), u
        with open(LEDGER, "a") as f:
            f.write(json.dumps(dict(kind="start", id=self.id, tag=self.tag, t=self.t0, est_s=self.est, used_before_s=round(u, 1),
                                    time=time.strftime("%F %T"))) + "\n")
        self._beat()
        atexit.register(self._end, "atexit")
        return self

    def _beat(self):
        HEART.write_text(json.dumps(dict(id=self.id, t=time.time())))

    def left(self):
        return self.cap - self.used0 - (time.time() - self.t0)

    def watchdog(self, margin_s=5.0):
        """Hard runtime watchdog: terminate the whole process when the allowance is exhausted."""
        import os
        import threading

        def run():
            while not getattr(self, "_done", False):
                if self.left() < margin_s:
                    self._end("watchdog termination")
                    os._exit(3)
                self._beat()
                time.sleep(1.0)
        threading.Thread(target=run, daemon=True).start()

    def check(self, next_cost_s=0.0):
        self._beat()
        if self.left() < next_cost_s:
            raise BudgetExceeded(f"stop {self.tag}: {self.left():.0f} s left < next unit {next_cost_s:.0f} s")
        return self.left()

    def _end(self, how):
        if getattr(self, "_done", False):
            return
        self._done = True
        with open(LEDGER, "a") as f:
            f.write(json.dumps(dict(kind="end", id=self.id, tag=self.tag, seconds=round(time.time() - self.t0, 1), how=how,
                                    time=time.strftime("%F %T"))) + "\n")

    def __exit__(self, et, ev, tb):
        self._end("exception: " + repr(ev)[:200] if et else "ok")
        return False
