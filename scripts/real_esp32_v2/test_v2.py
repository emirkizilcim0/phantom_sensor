"""Fast unit tests for pilot v2 (CPU, seconds).   python scripts/real_esp32_v2/test_v2.py"""
import json, sys, tempfile, unittest
from collections import Counter
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from real_esp32_v2 import common as C, plan as P, qc as Q, record as R  # noqa: E402

ROOM = dict(room="R01", building="B01", leg_m=1.2, channel=11, wall_material="plasterboard", tx_route={"TX1": [3.0, 1.0]},
            positions_route={f"P{i + 1}": p for i, p in enumerate([[-2.2, -2.0], [-0.8, -2.2], [0.8, -2.0], [2.2, -2.3],
                                                                    [-2.0, -3.6], [-0.6, -3.8], [0.9, -3.5], [2.3, -3.9]])})


class T(unittest.TestCase):
    def test_layout_fixture(self):
        self.assertTrue(C.layout_self_test())
        k = np.asarray(C.SUBCARRIERS)
        row = C.fixture_row(k, -k)
        self.assertTrue(all(row[b] == 0 for b in C.NULL_BYTES))

    def test_parse_esp_csi_line(self):
        k = np.asarray(C.SUBCARRIERS)
        row = C.fixture_row(k % 20, -(k % 7))
        line = 'CSI_DATA,7,aa:bb:cc:dd:ee:ff,-55,11,1,0,0,1,1,0,0,0,0,-95,0,11,1,123456,0,128,0,128,0,"[' + ",".join(map(str, row)) + ']"'
        p = C.parse_line(line)
        self.assertEqual((p["format"], p["n"], p["channel"], p["local_timestamp"], p["len"]), ("esp-csi", 128, 11, 123456, 128))
        z = C.to_complex(p["data"])
        self.assertTrue(np.array_equal(z.real, k % 20) and np.array_equal(z.imag, -(k % 7)))
        self.assertIsNone(C.parse_line("garbage without data"))
        self.assertEqual(C.parse_line("[1,2,3]")["format"], "bare")

    def test_room_validation(self):
        C.validate_room(ROOM)
        bad = json.loads(json.dumps(ROOM)); bad["positions_route"]["P2"] = [-2.1, -2.0]
        with self.assertRaises(ValueError):
            C.validate_room(bad)
        bad = json.loads(json.dumps(ROOM)); del bad["positions_route"]["P8"]
        with self.assertRaises(ValueError):
            C.validate_room(bad)

    def test_plan_balance(self):
        plan = P.make_plan(ROOM, 2101, "pilot")
        tr = plan["trials"]
        self.assertEqual(plan["counts"], dict(occupied=96, empty=12, visible_passerby=8))
        for b in (1, 2, 3):
            occ = [t for t in tr if t["block"] == b and t["kind"] == "occupied"]
            self.assertEqual(Counter((t["position"], t["activity"], t["route"]) for t in occ).most_common(1)[0][1], 1)
            self.assertEqual(len(occ), 32)
            dist = Counter(t["position"] for t in occ if t["disturbance"] != "none")
            self.assertEqual(sorted(dist.values()), [1] * 8)
        neg = [t for t in tr if t["kind"] != "occupied"]
        self.assertEqual(Counter(t["route"] for t in neg), Counter({"straight": 10, "L": 10}))
        self.assertEqual([sum(t["block"] == b for t in neg) for b in (1, 2, 3)], [6, 8, 6])
        self.assertEqual(len({p for pr in plan["swap_pairs"] for p in pr}), 8)
        self.assertEqual(plan["plan_sha256"], P.make_plan(ROOM, 2101, "pilot")["plan_sha256"])       # reproducible

    def test_attempts_never_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            C.write_json(Path(d) / "rooms/R01/room.json", ROOM)
            plan = P.make_plan(ROOM, 1, "rehearsal")
            C.write_json(Path(d) / "rooms/R01/plan.json", plan)
            a = R.AttemptWriter(d, "R01", "T001", {}); a.finish()
            b = R.AttemptWriter(d, "R01", "T001", {}); b.finish()
            self.assertNotEqual(a.attempt, b.attempt)
            self.assertTrue(a.attempt.startswith("T001__a01__") and b.attempt.startswith("T001__a02__"))
            with self.assertRaises(SystemExit):
                R.AttemptWriter(d, "R01", "T001_r1", {})                  # retries use the PLANNED id, never a suffix

    def test_events(self):
        ok = [dict(t=0, key="b"), dict(t=1, key="s"), dict(t=11, key="e"), dict(t=11.5, key="d"), dict(t=15, key="s"),
              dict(t=25, key="e"), dict(t=25.5, key="t"), dict(t=28, key="d"), dict(t=32, key="s"), dict(t=42, key="e"), dict(t=43, key="q")]
        self.assertEqual(Q.parse_windows(ok)[1], [])
        bad = ok[:3] + [dict(t=5, key="d")] + ok[3:]
        self.assertTrue(any("inside" in p for p in Q.parse_windows(sorted(bad, key=lambda e: e["t"]))[1]))
        self.assertTrue(Q.parse_windows(ok[:-1])[1])
        self.assertTrue(Q.parse_windows(ok[:-1] + [dict(t=42.5, key="x"), dict(t=43, key="q")])[1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
