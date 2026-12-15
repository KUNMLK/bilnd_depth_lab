import ast
import contextlib
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import gymnasium as gym
import torch
from rsl_rl.modules import ActorCritic
from bilnd_depth_lab import TASKS
from bilnd_depth_lab.models import Mirror, DepthStudent, load_actor
from bilnd_depth_lab.distill import train_student

torch.set_num_threads(2)
root = Path(__file__).resolve().parents[1]
robot = ast.parse((root / "source/bilnd_depth_lab/bilnd_depth_lab/robot.py").read_text())
names = next(ast.literal_eval(k.value) for k in ast.walk(robot)
             if isinstance(k, ast.keyword) and k.arg == "joint_sdk_names")


class MockEnv:
    device = "cpu"
    unwrapped = SimpleNamespace(scene={"robot": SimpleNamespace(joint_names=names)})

    def get_observations(self):
        p = torch.randn(4, 480)
        return p, {"observations": dict(policy=p, depth=torch.rand(4, 7296), teacher=torch.randn(4, 286))}

    def step(self, act):
        assert act.shape == (4, 29) and torch.isfinite(act).all()
        p, info = self.get_observations()
        return p, torch.rand(4), torch.zeros(4), info


class Native(unittest.TestCase):
    def test_tasks(self):
        self.assertEqual(len(TASKS), 3)
        for task in TASKS:
            self.assertTrue(gym.spec(task).kwargs["env_cfg_entry_point"].startswith("bilnd_depth_lab."))

    def test_mirror(self):
        m = Mirror(names, "cpu")
        batch = (torch.randn(8, 480), torch.rand(8, 7296), torch.randn(8, 29))
        for x, y in zip(batch, m(*m(*batch))):
            torch.testing.assert_close(x, y)

    def test_ppo_and_distill(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            log = Path(tmp)
            path = log / "model.pt"
            for size in (480, 286):
                net = ActorCritic(size, 286, 29, actor_hidden_dims=[512, 256, 128],
                                  critic_hidden_dims=[512, 256, 128], activation="elu")
                torch.save({"model_state_dict": net.state_dict()}, path)
                x = torch.randn(8, size)
                actor = load_actor(path, size, "cpu")
                torch.testing.assert_close(actor(x), net.act_inference(x))
                self.assertFalse(any(p.requires_grad for p in actor.parameters()))
            with self.assertRaises(ValueError):
                load_actor(path, 480, "cpu")
            args = SimpleNamespace(teacher_checkpoint=path, resume=None, max_iterations=1,
                                   no_mirror=False, mix_steps=1)
            train_student(MockEnv(), args, log)
            args.resume = log / "student_1.pt"
            train_student(MockEnv(), args, log)
            ck = torch.load(log / "student_2.pt", weights_only=False)
            old = torch.load(args.resume, weights_only=False)
            self.assertFalse(torch.equal(old["student"]["cnn.0.weight"], ck["student"]["cnn.0.weight"]))
            model = DepthStudent().eval()
            model.load_state_dict(ck["student"])
            p, info = MockEnv().get_observations()
            d = info["observations"]["depth"]
            self.assertFalse(torch.allclose(model(p, d), model(p, torch.zeros_like(d))))


if __name__ == "__main__":
    unittest.main()
