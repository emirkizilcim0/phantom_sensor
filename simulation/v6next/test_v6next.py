"""CPU unit tests for the V6-next code (model, inputs, body operator, synthetic control).

    python simulation/v6next/test_v6next.py
"""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing"), str(ROOT / "simulation/v6next")]
import torch  # noqa: E402

import model_v6 as M  # noqa: E402


def rand_inputs(B=4, S=3):
    g = torch.Generator().manual_seed(0)
    return (torch.randn(B, S, 250, 52, generator=g), torch.randn(B, S, 6, generator=g),
            torch.randint(0, 2, (B, S, 3, 64, 64), generator=g).float())


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.net = M.V6Loc().eval()

    def test_shapes_and_probability(self):
        x, geo, maps = rand_inputs()
        o = self.net(x, geo, maps)
        self.assertEqual(o["p"].shape, (4, M.GRID_OUT ** 2))
        self.assertTrue(torch.allclose(o["p"].sum(-1), torch.ones(4), atol=1e-5))
        self.assertEqual(o["xy"].shape, (4, 2))

    def test_causal_stops(self):
        x, geo, maps = rand_inputs()
        m = torch.ones(4, 3); m[:, 2] = 0
        a = self.net(x, geo, maps, m)["logits"]
        x2, maps2, geo2 = x.clone(), maps.clone(), geo.clone()
        x2[:, 2] += 3; maps2[:, 2] = 1 - maps2[:, 2]; geo2[:, 2] += 1
        b = self.net(x2, geo2, maps2, m)["logits"]
        self.assertLess(float((a - b).abs().max()), 1e-5)

    def test_drop_csi_removes_csi_dependence(self):
        x, geo, maps = rand_inputs()
        d = torch.ones(4, dtype=torch.bool)
        a = self.net(x, geo, maps, drop_csi=d)["logits"]
        b = self.net(torch.randn_like(x), geo, maps, drop_csi=d)["logits"]
        self.assertLess(float((a - b).abs().max()), 1e-5)

    def test_csi_changes_output(self):
        x, geo, maps = rand_inputs()
        a = self.net(x, geo, maps)["xy"]
        b = self.net(torch.randn_like(x), geo, maps)["xy"]
        self.assertGreater(float((a - b).abs().max()), 0.0)

    def test_unknown_tx_inputs_are_zeroed(self):
        import train_v6 as T

        class FakeDS:
            def context(self, idx):
                n = len(idx)
                return (np.ones((n, 3, 2), np.float32), np.full((n, 2), 7.0, np.float32), np.ones((n, 3), np.float32), ["r"] * n)
        inp = T.Inputs(FakeDS(), {"r": np.zeros((3, 3, 64, 64), np.uint8)})
        geo, _ = inp.ctx([0, 1], "v6", tx_known=False)
        self.assertEqual(float(geo[..., 2:5].abs().max()), 0.0)            # Tx coordinates and flag hidden
        geo, _ = inp.ctx([0, 1], "v6", tx_known=True)
        self.assertEqual(float(geo[..., 2].max()), 7.0)

    def test_soft_target_is_training_only_distribution(self):
        t = M.soft_target(torch.tensor([[0.0, 1.0]]))
        self.assertAlmostEqual(float(t.sum()), 1.0, places=5)


class BodyTests(unittest.TestCase):
    def test_hybrid_validation_gate_G0(self):
        import body_hybrid_po as H
        r = H.validate()
        self.assertLess(r["V1_hybrid_vs_spherical_PO_dB"]["median_abs"], 1.5)
        self.assertLess(abs(r["V2_plate_monostatic_rcs_error_dB"]), 0.5)
        self.assertLess(r["V6_translation_phase_rel_error"], 0.02)

    def test_po_box_go_glints(self):
        import body_po as BP
        f = BP.box_facets(0.4, 0.2)
        tx = np.array([2.5, 2.0, 1.0])
        hits = [BP.go_field(f, 1.7, BP.WOOD, tx, np.array([x, 3.0, 0.3]), np.zeros(3), 0.0)[1] for x in np.arange(-3, 3, 0.5)]
        self.assertEqual(sum(hits), 0)                                     # no specular point on the faces here


class SynthTests(unittest.TestCase):
    def test_noise_only_control_has_no_person(self):
        import synth_cue as S
        L = {"stops": np.zeros((3, 2), np.float32), "tx": np.array([2.0, 1.0], np.float32)}
        pc = S.person_cfr(L, np.array([1.0, 2.0]), np.zeros((3, 10, 2), np.float32), 10.0, 0.0)
        self.assertEqual(float(np.abs(pc).max()), 0.0)

    def test_inputs_contain_no_target(self):
        import inspect
        import train_v6 as T
        src = inspect.getsource(T.Inputs)
        self.assertNotIn("target", src)                                     # inputs never read labels


if __name__ == "__main__":
    unittest.main(verbosity=2)
