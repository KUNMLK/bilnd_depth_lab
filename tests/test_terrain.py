from pathlib import Path
from types import SimpleNamespace
import importlib.util
import unittest
import numpy as np
import torch
import trimesh
from bilnd_depth_lab import terrains as t

cfg = SimpleNamespace(size=(8., 8.), seed=42)


class MeshTests(unittest.TestCase):
    def test_all_levels(self):
        for fn in (t.gaps, t.stepping_stones, t.random_stairs):
            for d in [0., *((i + 0.5) / 9 for i in range(9)), 1.]:
                parts, origin = fn(d, cfg)
                np.testing.assert_allclose(origin, [4, 4, 0])
                mesh = trimesh.util.concatenate(parts)
                self.assertTrue(np.isfinite(mesh.vertices).all())
                self.assertTrue((mesh.area_faces > 0).all())
                np.testing.assert_allclose(mesh.bounds[:, :2], [[0, 0], [8, 8]], atol=1e-7)
                self.assertTrue((parts[0].extents[:2] >= 1.8 - 1e-6).all())
                self.assertAlmostEqual(parts[0].bounds[1, 2], 0)
                self.assertAlmostEqual(parts[-1].bounds[1, 2], t.PIT)

    def test_progression(self):
        for d in (0., 0.5, 1.):
            gap = t.gaps(d, cfg)[0]
            self.assertAlmostEqual(gap[3].bounds[0, 0] - gap[0].bounds[1, 0], .08 + .24*d)
            stones = t.stepping_stones(d, cfg)[0][5:-1]
            self.assertEqual(len(stones), 112)
            for stone in stones:
                self.assertAlmostEqual(stone.extents[0], .545 - .145*d)
            stairs = t.random_stairs(d, cfg)[0]
            heights = [0.] + [p.bounds[1, 2] for p in stairs[1:-1:4]]
            self.assertAlmostEqual(heights[-1], 0)
            self.assertTrue((np.abs(np.diff(heights)) <= .045 + .125*d + 1e-8).all())
            self.assertGreater(np.std(np.diff(heights)[:4]), 0)

    def test_scan_over_void(self):
        file = Path(t.__file__).parent / "mdp/observations.py"
        spec = importlib.util.spec_from_file_location("observation_test", file)
        obs = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(obs)
        hits = torch.zeros(2, 187, 3)
        hits[0, 93, 2] = t.PIT
        hits[1, :, 2] = float("inf")
        class Scene(dict):
            env_origins = torch.zeros(2, 3)
        env = SimpleNamespace(scene=Scene(height_scanner=SimpleNamespace(data=SimpleNamespace(ray_hits_w=hits)),
                                          robot=SimpleNamespace(data=SimpleNamespace(root_pos_w=torch.tensor([[0.,0.,.78]]*2)))))
        torch.testing.assert_close(obs.ground_z(env), torch.zeros(2))
        self.assertAlmostEqual(obs.terrain_profile(env)[0,93].item(), .85, places=5)
