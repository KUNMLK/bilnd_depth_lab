"""Set UNITREE_MUJOCO_DIR for the optional official G1 integration tests."""
import os
import unittest
from pathlib import Path

import numpy as np

try:
    import mujoco as mj
except ImportError:
    mj = None

ROOT = os.getenv("UNITREE_MUJOCO_DIR")


@unittest.skipUnless(ROOT and mj, "Set UNITREE_MUJOCO_DIR and install MuJoCo")
class Transfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from bilnd_depth_lab import sim2sim as sim
        cls.sim = sim
        cls.flat = sim.scene(ROOT, "flat", 5, 42)
        cls.track = sim.scene(ROOT, "course", 5, 42)

    def test_joint_order_and_pd(self):
        s = self.sim
        order = s.policy_order(Path("unused"), s.SDK[::-1])
        robot = s.Simulation(self.flat, order)
        self.assertEqual(robot.motor.tolist(), order)
        np.testing.assert_allclose(robot.d.qpos[7:], s.HOME)
        action = np.zeros(29)
        action[0] = 1
        robot.step(action)
        self.assertAlmostEqual(robot.d.time, .02)
        self.assertGreater(robot.d.qpos[-1], 0)
        self.assertTrue(np.all(np.abs(robot.d.ctrl[robot.motor]) <= robot.limit))
        with self.assertRaises(ValueError):
            s.policy_order(Path("unused"), s.SDK[:-1])

    def test_history_and_depth(self):
        s = self.sim
        robot = s.Simulation(self.flat, s.ISAAC_TO_SDK)
        p, depth = robot.observe("student", [.5, 0, 0])
        self.assertEqual((p.size, depth.size), (480, 7296))
        np.testing.assert_allclose(depth[:2432], depth[-2432:])
        np.testing.assert_allclose(robot.heights(), .02, atol=1e-6)
        # Optical-axis depth on a level floor is constant across each row.
        image = robot.depth().reshape(38, 64)
        self.assertLess(image[-1, 32], image[0, 32])
        np.testing.assert_allclose(image[:, 0], image[:, 32], atol=1e-6)
        robot.last = np.arange(29)
        p, = robot.observe("blind", [.1, 0, 0])
        np.testing.assert_allclose(p[30:45:3], [.5]*4 + [.1])
        np.testing.assert_allclose(p[-29:], robot.last)

    def test_track(self):
        s = self.sim
        robot = s.Simulation(self.track, s.ISAAC_TO_SDK)
        group = self.track.geom("track_0").group[0]
        self.assertTrue(mj.MjvOption().geomgroup[group])
        robot.d.qpos[0] = 1.5
        mj.mj_forward(self.track, robot.d)
        obs, = robot.observe("teacher", [.5, 0, 0])
        self.assertEqual(obs.size, 286)
        heights = obs[99:].reshape(11, 17)
        self.assertGreater(heights[5, 0], heights[5, -1])
        self.assertLess(robot.depth().min(), 3.)

    def test_raycast_outputs(self):
        import tempfile
        s = self.sim
        robot = s.Simulation(self.flat, s.ISAAC_TO_SDK)
        _, obs = robot.observe("student", [.5, 0, 0])
        image = robot.rays.image
        scan = robot.rays.scan()
        self.assertEqual(scan.pos_w.shape, (11, 17, 3))
        self.assertEqual(image.pos_w.shape, (38, 64, 3))
        np.testing.assert_allclose(scan.pos_w[..., 2], 0, atol=1e-10)
        np.testing.assert_allclose(image.pos_w[image.valid, 2], 0, atol=1e-10)
        np.testing.assert_allclose(image.pos_b[image.valid, 0], image.clean[image.valid])
        self.assertTrue(np.isnan(image.pos_w[~image.valid]).all())
        np.testing.assert_array_equal(image.clean, image.depth)
        scene = mj.MjvScene(self.flat, maxgeom=300)
        robot.rays.draw(scene, True, True)
        self.assertGreater(scene.ngeom, 187)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sensor.npz"
            robot.rays.save(path)
            with np.load(path) as data:
                np.testing.assert_allclose(data["camera_depth"].ravel()/3, obs[-2432:])
                np.testing.assert_array_equal(data["scan_profile"], scan.profile)
        _, after = robot.observe("student", [.5, 0, 0])
        np.testing.assert_array_equal(after, obs)

    def test_noisy_depth(self):
        from bilnd_depth_lab.raycaster import DepthNoise
        s = self.sim
        noise = DepthNoise(gaussian=.01, uniform=.02, dropout=.2)
        a, b = [s.Simulation(self.track, s.ISAAC_TO_SDK, noise=noise, seed=7) for _ in range(2)]
        for _ in range(2):
            _, obs = a.observe("student", [.5, 0, 0])
            frame = a.rays.image
            np.testing.assert_array_equal(frame.depth, b.rays.camera().depth)
            self.assertTrue(frame.lost.any())
            self.assertTrue((frame.depth[frame.lost] == 0).all())
            self.assertTrue((frame.depth[~frame.valid] == 3).all())
            np.testing.assert_allclose(obs[-2432:], frame.depth.ravel()/3)
        with self.assertRaises(ValueError):
            DepthNoise(dropout=1.1)
