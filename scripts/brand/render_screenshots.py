"""Headless screenshots of the Phantom Sensor simulator for the README (recorded radio, no GPU).

    python -B scripts/brand/render_screenshots.py

Uses the T06 recorded listen (simulation/v6next/t6_smoke.py) and the T28 display fixture
(simulation/v6next/verify_dual.py), which fakes two earlier stops, so the T26 funnel is shown. The fixture's
own assertions run first, so this is also a display regression test. Writes docs/assets/simulator_*.png.
"""
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "simulation" / "v6next"), str(ROOT / "slam"), str(ROOT)]
OUT = ROOT / "docs" / "assets"


def shots(w):
    import verify_dual as v
    tmp = Path(tempfile.mkdtemp())
    v.DOC = tmp                                   # leave the T28 report screenshots untouched
    save = w.pg.image.save

    def hook(surface, name):
        save(surface, name)
        if Path(name).name == "ui_fixture.png":   # the fixture has just built the T26 funnel: our shots
            truth, detail, page = w.show_truth, w.detail, w.ui.page
            w.show_truth, w.detail, w.ui.page = True, False, "Decisions"
            w.draw()
            save(w.screen, str(OUT / "simulator_t26.png"))
            w.detail, w.ui.page = True, "Signals"
            w.draw()
            save(w.screen, str(OUT / "simulator_signals.png"))
            w.show_truth, w.detail, w.ui.page = truth, detail, page
            w.draw()

    w.pg.image.save = hook
    try:
        v.ui(w)                                   # display regression with its own assertions
    finally:
        w.pg.image.save = save
    shutil.copy(tmp / "two_tracks_fixture.png", OUT / "simulator_tracks.png")
    shutil.rmtree(tmp, ignore_errors=True)
    print("screenshots written to", OUT, flush=True)


def main():
    import torch
    import t6_smoke as smoke
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    smoke.main(False, shots)


if __name__ == "__main__":
    main()
