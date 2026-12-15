"""Unitree-style deployment parameters and PyTorch checkpoint loading."""
import json
from pathlib import Path

import numpy as np
import torch

from .models import DepthStudent, load_actor

# Unitree RL Lab deploy/robots/g1_29dof/config/policy/velocity/v0/params/deploy.yaml
ISAAC_TO_SDK = [0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10, 16, 23, 5, 11,
                17, 24, 18, 25, 19, 26, 20, 27, 21, 28]
SIDES = ("left", "right")
LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
SDK = ([f"{s}_{j}_joint" for s in SIDES for j in LEG]
       + ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
       + [f"{s}_{j}_joint" for s in SIDES for j in ARM])
# Match this project's robot.py in SDK order, including the lower ankle torque limit.
HOME = np.array([-.1, 0, 0, .3, -.2, 0] * 2 + [0]*3
                + [.3, .25, 0, .97, .15, 0, 0] + [.3, -.25, 0, .97, -.15, 0, 0])
KP = np.array([100, 100, 100, 150, 40, 40]*2 + [200] + [40]*16)
KD = np.array([2, 2, 2, 4, 2, 2]*2 + [5]*3 + [1]*14)
LIMIT = np.array([88, 139, 88, 139, 25, 25]*2 + [88, 25, 25] + [25]*5 + [5]*2 + [25]*5 + [5]*2)
DT = .02


def policy_order(path, names=None):
    if names is None and not path.is_file() and path.with_name("deployment.json").exists():
        names = json.loads(path.with_name("deployment.json").read_text())["joint_names"]
    if names is None and not path.is_file():
        print("Using Unitree G1 29-DoF default Isaac joint order")
        return ISAAC_TO_SDK
    if names is None:
        names = json.loads(path.read_text())
    if sorted(names) != sorted(SDK):
        raise ValueError(f"Expected all 29 G1 joint names in {path}")
    return [SDK.index(name) for name in names]


def load_pt(role, path):
    metadata = path.with_name("joint_names.json")
    if role != "student":
        return load_actor(path, 286 if role == "teacher" else 480, "cpu"), policy_order(metadata)
    state = torch.load(path, map_location="cpu", weights_only=False)
    if "student" not in state:
        raise ValueError("Expected a distilled student checkpoint")
    student = DepthStudent()
    student.load_state_dict(state["student"])
    return student.eval(), policy_order(metadata, state.get("joints"))


INPUTS = {"blind": {"obs": 480}, "teacher": {"obs": 286}, "student": {"obs": 480, "depth": 7296}}


def default_config(role, order):
    terms = dict(base_ang_vel=(3, .2), projected_gravity=(3, 1.), velocity_commands=(3, 1.),
                 joint_pos_rel=(29, 1.), joint_vel_rel=(29, .05), last_action=(29, 1.))
    if role == "teacher":
        terms = dict(base_lin_vel=(3, 1.), **terms, terrain=(187, 1.))
    observations = {
        key: dict(scale=[scale]*width, history_length=1 if role == "teacher" else 5,
                  params={"command_name": "base_velocity"} if key == "velocity_commands" else {}, clip=None)
        for key, (width, scale) in terms.items()
    }
    cfg = dict(schema_version=1, role=role, inputs=INPUTS[role].copy(), joint_ids_map=order,
               joint_names=[SDK[i] for i in order], step_dt=DT, stiffness=KP.tolist(),
               damping=KD.tolist(), effort_limit=LIMIT.tolist(), default_joint_pos=HOME[order].tolist(),
               actions={"JointPositionAction": dict(scale=[.25]*29, offset=HOME[order].tolist(),
                                                     joint_names=[".*"], joint_ids=None, clip=None)},
               commands={"base_velocity": {"ranges": dict(lin_vel_x=[-.5, 1.], lin_vel_y=[-.3, .3],
                                                               ang_vel_z=[-.3, .3])}},
               observations=observations)
    if role == "student":
        cfg["depth"] = dict(width=64, height=38, history_length=3, max_distance=3.,
                            type="distance_to_image_plane", scale=1/3)
    if role == "teacher":
        cfg["height_scan"] = dict(rows=11, columns=17, resolution=.1, ordering="xy", offset=.78)
    return cfg


def vector(value, width):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.broadcast_to(np.asarray(value, dtype=float).squeeze(), (width,)).tolist()


def training_config(env, role):
    """Capture nominal actuator settings from the live Isaac Lab environment."""
    robot = env.scene["robot"]
    order = [SDK.index(name) for name in robot.joint_names]
    cfg = default_config(role, order)
    cfg["step_dt"] = float(env.step_dt)
    if list(env.cfg.scene.robot.joint_sdk_names) != SDK:
        raise ValueError("G1 SDK order differs from the deployment model")
    for key, attr in (("stiffness", "default_joint_stiffness"), ("damping", "default_joint_damping"),
                      ("effort_limit", "joint_effort_limits")):
        sdk = np.empty(29)
        sdk[order] = vector(getattr(robot.data, attr)[0], 29)
        cfg[key] = sdk.tolist()
    cfg["default_joint_pos"] = vector(robot.data.default_joint_pos[0], 29)
    term = env.action_manager.get_term("JointPositionAction")
    for name in ("scale", "offset"):
        value = getattr(term, "_" + name)
        cfg["actions"]["JointPositionAction"][name] = vector(value[0] if torch.is_tensor(value) else value, 29)
    manager = env.observation_manager
    if list(manager.active_terms["policy"]) != list(cfg["observations"]):
        raise ValueError("Unsupported policy observation layout")
    for spec, live in zip(cfg["observations"].values(), manager._group_obs_term_cfgs["policy"], strict=True):
        spec["scale"] = vector(1. if live.scale is None else live.scale, len(spec["scale"]))
        spec["history_length"] = live.history_length or 1
    ranges = env.cfg.commands.base_velocity.limit_ranges
    cfg["commands"] = {"base_velocity": {"ranges": {k: list(getattr(ranges, k))
                         for k in ("lin_vel_x", "lin_vel_y", "ang_vel_z")}}}
    validate(cfg, role)
    return cfg


def validate(cfg, role):
    order = cfg["joint_ids_map"]
    if sorted(order) != list(range(29)) or cfg["joint_names"] != [SDK[i] for i in order]:
        raise ValueError("Invalid G1 joint map")
    expected = default_config(role, order)
    for key in ("schema_version", "role", "inputs", "step_dt", "depth", "height_scan"):
        if cfg.get(key) != expected.get(key):
            raise ValueError(f"Incompatible deployment field: {key}")
    action = cfg["actions"]["JointPositionAction"]
    for key in ("default_joint_pos", "stiffness", "damping", "effort_limit", "scale", "offset"):
        values = np.asarray(action[key] if key in action else cfg[key], dtype=float)
        if values.shape != (29,) or not np.isfinite(values).all():
            raise ValueError(f"Invalid {key}")
        if key in ("stiffness", "damping", "effort_limit") and (values < 0).any():
            raise ValueError(f"Negative {key}")
    if list(cfg["observations"]) != list(expected["observations"]):
        raise ValueError("Observation order mismatch")
    for key, term in cfg["observations"].items():
        ref = expected["observations"][key]
        scales = np.asarray(term["scale"], dtype=float)
        if (term["history_length"] != ref["history_length"] or scales.shape != (len(ref["scale"]),)
                or not np.isfinite(scales).all()):
            raise ValueError(f"Invalid observation term: {key}")


def checkpoint_config(path, role, order):
    metadata = path.with_name("deployment.json")
    if metadata.exists():
        cfg = json.loads(metadata.read_text())
        if cfg["joint_ids_map"] != order:
            raise ValueError("Checkpoint joint order differs from deployment.json")
    else:
        print("No deployment.json, using project defaults for legacy checkpoint")
        cfg = default_config(role, order)
    validate(cfg, role)
    return cfg


def digest(path):
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


class OnnxPolicy:
    def __init__(self, path, role):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.names = list(INPUTS[role])
        layout = [(v.name, v.shape, v.type) for v in self.session.get_inputs()]
        if layout != [(k, [1, n], "tensor(float)") for k, n in INPUTS[role].items()]:
            raise ValueError(f"Unexpected ONNX input layout: {layout}")
        if [(v.name, v.shape) for v in self.session.get_outputs()] != [("actions", [1, 29])]:
            raise ValueError("Expected one [1, 29] actions output")

    def __call__(self, *inputs):
        batch = {k: x.detach().cpu().numpy() for k, x in zip(self.names, inputs, strict=True)}
        return torch.from_numpy(self.session.run(["actions"], batch)[0])


def load_policy(role, path):
    if path.suffix == ".onnx":
        import yaml
        params = path.parent.parent / "params" / "deploy.yaml"
        cfg = yaml.safe_load(params.read_text())
        validate(cfg, role)
        if digest(path) != cfg["onnx_sha256"]:
            raise ValueError("ONNX file does not match deploy.yaml")
        return OnnxPolicy(path, role), cfg
    actor, order = load_pt(role, path)
    return actor, checkpoint_config(path, role, order)


def export_bundle(role, path, output=None):
    """Check numerical equivalence before publishing the paired files."""
    import tempfile
    import onnx
    import yaml

    if path.suffix != ".pt":
        raise ValueError("Export requires a PyTorch .pt checkpoint")
    actor, order = load_pt(role, path)
    cfg = checkpoint_config(path, role, order)
    root = output or path.parent / "deploy" / path.stem
    root.mkdir(parents=True, exist_ok=True)
    model = root / "exported" / "policy.onnx"
    params = root / "params" / "deploy.yaml"
    inputs = INPUTS[role]
    gen = torch.Generator().manual_seed(42)
    with tempfile.TemporaryDirectory(dir=root) as tmp, torch.no_grad():
        temp = Path(tmp) / model.name
        example = tuple(torch.zeros(1, n) for n in inputs.values())
        torch.onnx.export(actor.eval(), example, str(temp), input_names=list(inputs),
                          output_names=["actions"], opset_version=17, dynamo=False)
        onnx.checker.check_model(str(temp))
        runtime = OnnxPolicy(temp, role)
        error = 0.
        for _ in range(4):
            batch = tuple((torch.rand if name == "depth" else torch.randn)(1, n, generator=gen)
                          for name, n in inputs.items())
            expected, actual = actor(*batch), runtime(*batch)
            torch.testing.assert_close(expected, actual, rtol=1e-4, atol=1e-5)
            error = max(error, (expected - actual).abs().max().item())
        cfg.update(onnx_sha256=digest(temp), checkpoint=path.name)
        config = temp.with_suffix(".yaml")
        config.write_text(yaml.safe_dump(cfg, sort_keys=False))
        model.parent.mkdir(exist_ok=True)
        params.parent.mkdir(exist_ok=True)
        temp.replace(model)
        config.replace(params)
    print(f"Exported {model} and {params} (max action error {error:.3g})", flush=True)
    return model
