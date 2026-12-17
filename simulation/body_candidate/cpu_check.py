"""Offline mesh and motion checks. No CUDA, Sionna path solving or project caches."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .phantom import Breath, export, make_body
from .scene_adapter import DiagnosticBody, segment_motion, mission_boxes, check_clearance, cache_key


class Check(unittest.TestCase):
    def test_mesh(self):
        for kind in ("segmented", "compact", "screen"):
            for yaw in (0, 35, 90, 180):
                parts = make_body(kind, yaw)
                v = np.vstack([p.vertices for p in parts])
                self.assertEqual(len(parts), 16 if kind == "segmented" else 1)
                self.assertTrue(np.isfinite(v).all())
                np.testing.assert_allclose((v[:, 2].min(), v[:, 2].max()), (.002, 1.722))
                self.assertLess(np.linalg.norm(v[:, :2], axis=1).max(), .30)
                for p in parts:
                    a, b, c = p.vertices[p.faces].transpose(1, 0, 2)
                    self.assertTrue((np.linalg.norm(np.cross(b-a, c-a), axis=1) > 1e-8).all())
                    edges = Counter((i, j) for f in p.faces for i, j in zip(f, np.roll(f, -1)))
                    self.assertEqual(max(edges.values()), 1)
                    boundary = sum((j, i) not in edges for i, j in edges)
                    self.assertEqual(boundary, 12 if kind == "screen" else 0)
                    if kind != "screen":
                        self.assertGreater(np.sum(a * np.cross(b, c)) / 6, 0)

    def test_joints(self):
        expected = {frozenset(pair) for pair in [
            ("head","neck"),("neck","thorax"),("thorax","abdomen")]}
        for side in ("left_", "right_"):
            for chain in (["thorax",side+"upper_arm",side+"forearm",side+"hand"],
                          ["abdomen",side+"thigh",side+"calf",side+"foot"]):
                expected.update(frozenset(pair) for pair in zip(chain, chain[1:]))
        parts = make_body()
        for i, first in enumerate(parts):
            for second in parts[i+1:]:
                a, b = sorted((first, second), key=lambda p: p.centre[0])
                v, u = a.vertices, b.vertices
                low, high = max(v[:,2].min(), u[:,2].min()), min(v[:,2].max(), u[:,2].max())
                if low > high:
                    continue
                levels = np.union1d(v[:,2], u[:,2])
                z = levels[(levels >= low) & (levels <= high)]
                def extent(vertices, op):
                    rings = vertices.reshape(-1, 6, 3)
                    return np.interp(z, rings[:,0,2], op(rings[:,:,0], axis=1))
                overlap = extent(v, np.max) - extent(u, np.min)
                if overlap.max() >= 0:
                    pair = frozenset((a.name, b.name))
                    self.assertIn(pair, expected)
                    self.assertGreaterEqual(min(high-low, overlap.max()), .006-1e-9)
                    expected.remove(pair)
        self.assertFalse(expected)

    def test_seam_rays(self):
        import mitsuba as mi
        mi.set_variant("scalar_rgb")
        with TemporaryDirectory() as d:
            folder = Path(d)/"joints"
            spec = export(folder, "segmented")
            probes = [(0., z) for z in (1.049, 1.421, 1.484)]
            for sign in (-1,1):
                probes.extend((sign*x,z) for x,z in [(.106,.087),(.10,.447),(.08,.784),
                              (.201,.766),(.198,1.039),(.158,1.369)])
            for t in (1.,3.):
                objects = {}
                for p in spec["parts"]:
                    name = p["name"]
                    pos = np.asarray(p["centre_m"])
                    if name in ("thorax","abdomen"):
                        pos += Breath().offset(t, 0., name)
                    objects[name] = dict(type="obj", filename=str(folder/(name+".obj")),
                                        to_world=mi.ScalarTransform4f().translate(pos.tolist()))
                scene = mi.load_dict(dict(type="scene", **objects))
                for x,z in probes:
                    for dz in (-.0025,0.,.0025):
                        ray = mi.Ray3f(mi.Point3f(x,-3.,z+.002+dz), mi.Vector3f(0.,1.,0.))
                        self.assertTrue(scene.ray_test(ray), (x,z,dz,t))

    def test_clearance(self):
        with TemporaryDirectory() as d:
            spec = export(Path(d)/"parts","segmented")
            track = np.zeros((101,2))
            obstacle = [((.38,0),(.02,.04))]
            wall = mission_boxes(obstacle, [])
            check_clearance(spec,[0,0],track,wall)
            track[50,0] = .12
            with self.assertRaisesRegex(ValueError,"upper_arm"):
                check_clearance(spec,[0,0],track,wall)
            check_clearance(spec,[0,0],track,mission_boxes([],obstacle))
            with self.assertRaisesRegex(ValueError,"wall segment"):
                check_clearance(spec,[0,0],track,mission_boxes([],[]),segments=[([0,0],[1,1],.1)])
            track[50] = np.nan
            with self.assertRaises(ValueError):
                check_clearance(spec,[0,0],track,wall)

    def test_identity(self):
        with TemporaryDirectory() as d:
            spec = export(Path(d)/"a","compact")
            self.assertEqual(spec["edges"],54)
            self.assertEqual(spec,export(Path(d)/"b","compact"))
            self.assertEqual(Breath.for_mission(11), Breath.for_mission(11))
            self.assertNotEqual(Breath.for_mission(11), Breath.for_mission(12))
            def key(s,seed=1):
                return cache_key(s,[0,0],np.zeros((11,2)),None,scene_sha256="test",
                                 solver={"rays":100},tx=[1,0],rx=[0,1],seed=seed,start=0,count=10)
            self.assertNotEqual(key(spec),key(spec,101))
            self.assertNotEqual(key(spec),key(export(Path(d)/"c","compact",90)))

    def test_motion(self):
        with TemporaryDirectory() as d:
            spec = export(Path(d)/"a", "segmented", 90)
            names = [p["name"] for p in spec["parts"]]
            track = np.zeros((415, 2))
            def step(k):
                return dict(zip(names, segment_motion(spec, [4, 1], track, k, 10, Breath())))
            t0, t1, t2, t3 = step(0), step(10), step(100), step(300)
            for name in names:
                pos, vel = t0[name]
                np.testing.assert_allclose(pos + vel*.1, t1[name][0], atol=1e-10)
                change = t2[name][0] - t3[name][0]
                delta = {"thorax":-.004,"abdomen":-.005}.get(name,0.)
                np.testing.assert_allclose(change, [delta, 0, 0],
                                           atol=1e-10)
            with self.assertRaises(ValueError):
                step(410)
            with self.assertRaises(FileExistsError):
                export(Path(d)/"a", "screen")

    def test_mitsuba(self):
        import mitsuba as mi
        mi.set_variant("scalar_rgb")
        with TemporaryDirectory() as d:
            for kind in ("screen", "compact", "segmented"):
                folder = Path(d)/kind
                spec = export(folder, kind, 90)
                objects = {}
                for p in spec["parts"]:
                    obj = dict(type="obj", filename=str(folder/(p["name"]+".obj")),
                               to_world=mi.ScalarTransform4f().translate(p["centre_m"]))
                    objects[p["name"]] = obj
                scene = mi.load_dict(dict(type="scene", **objects))
                self.assertEqual(len(scene.shapes()), len(objects))
                # Cast through centre, both legs, above head and beyond shoulders.
                for z, y, hit in ((.38,0,kind != "segmented"), (.38,-.103,True), (.38,.103,True),
                                  (1.2,0,True), (1.6,0,True), (1.9,0,False), (1.3,.35,False)):
                    ray = mi.Ray3f(mi.Point3f(-3.,y,z), mi.Vector3f(1.,0.,0.))
                    self.assertEqual(bool(scene.ray_test(ray)), hit, (kind,z,y))

    def test_segment_dispatch(self):
        # A stub trace tests the adapter plumbing without claiming an RF result.
        from types import SimpleNamespace
        with TemporaryDirectory() as d:
            obj = DiagnosticBody.__new__(DiagnosticBody)
            obj.boxes = mission_boxes([], [])
            obj.segments = []
            obj.spec = export(Path(d)/"parts", "segmented")
            obj.objects = [SimpleNamespace() for _ in obj.spec["parts"]]
            calls = []
            def trace(n, seed):
                calls.append((n, seed))
                return np.ones((n, 52), dtype=np.complex64), 2, 1
            obj.base = SimpleNamespace(cfg={"seg":10}, trace=trace)
            h, valid, hits = obj.observe([1.,2.], np.zeros((125,2)), 101, 100, 24, Breath())
            self.assertEqual(calls, [(10,101), (10,101), (4,101)])
            self.assertEqual(h.shape, (24,52))
            self.assertEqual((valid, hits), ([2,2,2],[1,1,1]))
            self.assertEqual(sum(np.linalg.norm(p.velocity)>0 for p in obj.objects), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
