"""CPU checks for export, deployment metadata and both inference backends."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest

import torch
from bilnd_depth_lab import deployment as dep
from bilnd_depth_lab.models import DepthStudent, mlp


class Deployment(unittest.TestCase):
    def test_live_config(self):
        order = dep.ISAAC_TO_SDK
        names = [dep.SDK[i] for i in order]
        ref = dep.default_config("teacher", order)
        def row(x):
            return torch.tensor(x[order], dtype=torch.float32)[None]
        data = NS(default_joint_pos=row(dep.HOME), default_joint_stiffness=row(dep.KP),
                  default_joint_damping=row(dep.KD), joint_effort_limits=row(dep.LIMIT))
        action = NS(_scale=.19, _offset=data.default_joint_pos)
        specs = [NS(scale=torch.tensor(v["scale"]), history_length=0)
                 for v in ref["observations"].values()]
        obs = NS(active_terms={"policy": list(ref["observations"])}, _group_obs_term_cfgs={"policy": specs})
        limits = NS(lin_vel_x=(-1, 1), lin_vel_y=(-.3, .3), ang_vel_z=(-.5, .5))
        env = NS(scene={"robot": NS(data=data, joint_names=names)}, step_dt=.02,
                 action_manager=NS(get_term=lambda _: action), observation_manager=obs,
                 cfg=NS(scene=NS(robot=NS(joint_sdk_names=dep.SDK)), commands=NS(base_velocity=NS(limit_ranges=limits))))
        cfg = dep.training_config(env, "teacher")
        for name in ("stiffness", "damping", "effort_limit", "joint_ids_map"):
            self.assertEqual(cfg[name], ref[name])
        self.assertEqual(cfg["actions"]["JointPositionAction"]["scale"], [.19]*29)
        cfg["joint_ids_map"][0] = 6
        with self.assertRaises(ValueError):
            dep.validate(cfg, "teacher")

    def test_export(self):
        torch.set_num_threads(1)
        for role, layout in dep.INPUTS.items():
            with self.subTest(role=role), tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "test.pt"
                order = dep.ISAAC_TO_SDK[::-1]
                names = [dep.SDK[i] for i in order]
                if role == "student":
                    actor = DepthStudent()
                    actor.norm.update(torch.randn(32, 480) + 2.)
                    torch.save(dict(student=actor.state_dict(), joints=names), path)
                else:
                    actor = mlp(layout["obs"])
                    state = {"actor." + k: v for k, v in actor.state_dict().items()}
                    torch.save({"model_state_dict": state}, path)
                    path.with_name("joint_names.json").write_text(json.dumps(names))
                cfg = dep.default_config(role, order)
                cfg["stiffness"][0] = 113.
                path.with_name("deployment.json").write_text(json.dumps(cfg))
                model = dep.export_bundle(role, path)
                pt, raw = dep.load_policy(role, path)
                runtime, loaded = dep.load_policy(role, model)
                self.assertEqual(raw, cfg)
                self.assertEqual(loaded["joint_ids_map"], order)
                self.assertEqual(loaded["stiffness"][0], 113.)
                inputs = [torch.rand(1, width) for width in layout.values()]
                torch.testing.assert_close(pt(*inputs), runtime(*inputs), atol=1e-5, rtol=1e-4)
                with self.assertRaises(ValueError):
                    dep.load_policy("teacher" if role != "teacher" else "blind", model)
                model.write_bytes(b"wrong file")
                with self.assertRaisesRegex(ValueError, "does not match"):
                    dep.load_policy(role, model)
