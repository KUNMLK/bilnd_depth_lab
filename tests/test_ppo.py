"""Exercise both PPO roles on synthetic transitions with the real runner."""
import ast
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import torch
from rsl_rl.runners import OnPolicyRunner
from bilnd_depth_lab.models import augment_ppo, load_actor

robot = Path(__file__).resolve().parents[1] / "source/bilnd_depth_lab/bilnd_depth_lab/robot.py"
names = next(ast.literal_eval(k.value) for k in ast.walk(ast.parse(robot.read_text()))
             if isinstance(k, ast.keyword) and k.arg == "joint_sdk_names")[::-1]


class Env:
    num_actions = 29
    num_envs = 4
    device = "cpu"

    def __init__(self, n):
        self.n = n
        self.unwrapped = SimpleNamespace(scene={"robot": SimpleNamespace(joint_names=names)})

    def get_observations(self):
        p = torch.randn(4, self.n)
        return p, {"observations": {"policy": p, "critic": torch.randn(4, 286)}}

    def step(self, action):
        p, info = self.get_observations()
        return p, torch.rand(4), torch.zeros(4, dtype=torch.long), info


def config():
    src = Path(__file__).resolve().parents[1] / "source/bilnd_depth_lab/bilnd_depth_lab/ppo.py"
    base = next(t for t in ast.parse(src.read_text()).body if isinstance(t, ast.ClassDef))
    out = {}
    def decode(value):
        if isinstance(value, ast.Call):
            return {k.arg: decode(k.value) for k in value.keywords}
        return ast.literal_eval(value)

    for item in base.body:
        if isinstance(item, ast.Assign):
            out[item.targets[0].id] = decode(item.value)
    out["policy"]["class_name"] = "ActorCritic"
    out["algorithm"]["class_name"] = "PPO"
    return out


class PPO(unittest.TestCase):
    def test_reflection(self):
        env = Env(480)
        actions = torch.arange(29.).reshape(1, 29)
        _, a = augment_ppo(env, actions=actions)
        self.assertEqual(a[1, names.index("left_hip_roll_joint")], -actions[0, names.index("right_hip_roll_joint")])
        self.assertEqual(a[1, names.index("left_knee_joint")], actions[0, names.index("right_knee_joint")])
        for width, group in [(480, "policy"), (286, "policy"), (286, "critic")]:
            x = torch.arange(1., width + 1).reshape(1, width)
            y, act = augment_ppo(env, x, actions, group)
            torch.testing.assert_close(y[:1], x)
            torch.testing.assert_close(act, a)
            z, back = augment_ppo(env, y[1:], act[1:], group)
            torch.testing.assert_close(z[1:], x)
            torch.testing.assert_close(back[1:], actions)
            if width == 286:
                self.assertEqual(y[1, :12].tolist(), [1,-2,3,-4,5,-6,7,-8,9,10,-11,-12])
                torch.testing.assert_close(y[1, 99:116], x[0, -17:])
            else:
                self.assertEqual(y[1, :6].tolist(), [-1,2,-3,-4,5,-6])

    def test_runner(self):
        torch.set_num_threads(2)
        for n in [480, 286]:
            with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
                runner = OnPolicyRunner(Env(n), config(), log_dir=tmp, device="cpu")
                self.assertTrue(runner.alg.symmetry["use_data_augmentation"])
                self.assertTrue(runner.alg.symmetry["use_mirror_loss"])
                runner.learn(1)
                actor = load_actor(Path(tmp) / "model_0.pt", n, "cpu")
                x = torch.randn(4, n)
                torch.testing.assert_close(actor(x), runner.get_inference_policy()(x))
                runner.writer.close()
                resumed = OnPolicyRunner(Env(n), config(), log_dir=tmp, device="cpu")
                resumed.load(str(Path(tmp) / "model_0.pt"))
                resumed.current_learning_iteration += 1
                resumed.learn(1)
                self.assertTrue((Path(tmp) / "model_1.pt").is_file())
                resumed.writer.close()
