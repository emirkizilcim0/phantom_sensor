"""Single entry point for the real ESP32 localization pilot v2 (an installed site-packages module named 'scripts' shadows
the project folder, so run this file directly):

    python scripts/real_esp32_v2/pilot.py plan      --study STUDY --room R01 --seed 2101 [--scale pilot|rehearsal]
    python scripts/real_esp32_v2/pilot.py record    --study STUDY --room R01 --trial T007 --operator OP1 --participant S01 --lidar COM3 --csi COM4
    python scripts/real_esp32_v2/pilot.py qc        --study STUDY --room R01 --attempt <attempt id>
    python scripts/real_esp32_v2/pilot.py qc-all    --study STUDY --room R01            (QC every attempt without a QC result)
    python scripts/real_esp32_v2/pilot.py status    --study STUDY --room R01            (progress, failures, next trial)
    python scripts/real_esp32_v2/pilot.py dataset   --study STUDY --rooms R01 R02 --name main [--tx-known]
    python scripts/real_esp32_v2/pilot.py evaluate  --study STUDY --dataset main --out results_main
    python scripts/real_esp32_v2/pilot.py power     [--out FILE]
    python scripts/real_esp32_v2/pilot.py rehearsal --root DIR [--epochs 60]
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))                      # makes 'real_esp32_v2' importable as a package


def main():
    if len(sys.argv) < 2:
        print(__doc__); return
    cmd = sys.argv.pop(1)
    if cmd == "plan":
        from real_esp32_v2.plan import main as m
    elif cmd == "record":
        from real_esp32_v2.record import main as m
    elif cmd == "qc":
        from real_esp32_v2.qc import main as m
    elif cmd == "qc-all":
        from real_esp32_v2.tools import qc_all as m
    elif cmd == "status":
        from real_esp32_v2.tools import status as m
    elif cmd == "dataset":
        from real_esp32_v2.dataset import main as m
    elif cmd == "evaluate":
        from real_esp32_v2.evaluate import main as m
    elif cmd == "power":
        from real_esp32_v2.power import main as m
    elif cmd == "rehearsal":
        from real_esp32_v2.rehearsal import main as m
    else:
        print(__doc__); raise SystemExit(f"unknown command {cmd}")
    m()


if __name__ == "__main__":
    main()
