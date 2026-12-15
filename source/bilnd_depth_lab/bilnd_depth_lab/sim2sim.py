"""CPU MuJoCo evaluation for the three G1 policies. No Isaac Sim or DDS."""
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from . import course
from .deployment import DT, HOME, ISAAC_TO_SDK, SDK, default_config, policy_order
from .raycaster import RayCaster


def scene(root, terrain, level, seed):
    folder = Path(root).expanduser().resolve() / "unitree_robots/g1"
    xml = ET.parse(folder / "scene_29dof.xml").getroot()
    include = xml.find("include")
    robot = ET.parse(folder / include.get("file")).getroot()
    compiler = robot.find("compiler")
    compiler.set("meshdir", str(folder / compiler.get("meshdir", "meshes")))
    xml.remove(include)
    xml[:0] = list(robot)
    world = xml.findall("worldbody")[-1]
    floor = world.find("geom[@name='floor']")
    floor.set("group", "2")
    if terrain == "course":
        world.remove(floor)
        cfg = SimpleNamespace(size=course.SIZE, seed=seed)
        parts, origin = course.course_mesh((level + .5) / 9, cfg)
        for i, box in enumerate(parts):
            ET.SubElement(world, "geom", type="box", group="2", name=f"track_{i}",
                          size=" ".join(map(str, box.extents / 2)),
                          pos=" ".join(map(str, box.bounds.mean(0) - origin)),
                          rgba=".55 .62 .68 1" if i % 2 else ".45 .52 .59 1")
    model = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    if (model.nq, model.nv, model.nu) != (36, 35, 29) or model.jnt_type[0] != mj.mjtJoint.mjJNT_FREE:
        raise ValueError("Expected the official floating-base G1 29-DoF scene")
    if np.any((model.geom_group == 2) & (model.geom_bodyid != 0)):
        raise ValueError("Geometry group 2 is reserved for terrain")
    model.opt.timestep = .002
    model.vis.global_.offwidth, model.vis.global_.offheight = 1280, 720
    return model


def history(buffer, sample):
    if not buffer:
        buffer.extend([sample] * buffer.maxlen)
    else:
        buffer.append(sample)
    return np.stack(buffer)


class Simulation:
    def __init__(self, model, order, config=None, *, noise=None, seed=42):
        self.m = model
        self.d = mj.MjData(model)
        self.rays = RayCaster(model, self.d, noise, seed)
        joints = [model.joint(SDK[i]).id for i in order]
        self.q = model.jnt_qposadr[joints]
        self.v = model.jnt_dofadr[joints]
        motors = model.actuator_trnid[:, 0].tolist()
        self.motor = np.array([motors.index(j) for j in joints])
        cfg = config or default_config("blind", order)
        self.home = np.array(cfg["default_joint_pos"])
        self.kp = np.array(cfg["stiffness"])[order]
        self.kd = np.array(cfg["damping"])[order]
        self.limit = np.minimum(np.array(cfg["effort_limit"])[order], model.actuator_ctrlrange[self.motor, 1])
        action = cfg["actions"]["JointPositionAction"]
        self.scale, self.offset = np.array(action["scale"]), np.array(action["offset"])
        self.scales = {k: np.array(v["scale"]) for k, v in cfg["observations"].items()}
        self.d.qpos[2] = .8
        self.d.qpos[self.q] = self.home
        self.last = np.zeros(29)
        self.states, self.frames = deque(maxlen=5), deque(maxlen=3)
        mj.mj_forward(model, self.d)

    def depth(self):
        return self.rays.camera().depth.ravel()

    def heights(self):
        return self.rays.scan().profile.ravel()

    def observe(self, role, cmd):
        d = self.d
        rot = d.body("pelvis").xmat.reshape(3, 3)
        terms = dict(base_ang_vel=d.qvel[3:6], projected_gravity=-rot[2], velocity_commands=cmd,
                     joint_pos_rel=d.qpos[self.q] - self.home, joint_vel_rel=d.qvel[self.v], last_action=self.last)
        scales = self.scales
        if role == "teacher":
            terms = dict(base_lin_vel=rot.T @ d.qvel[:3], **terms, terrain=self.heights())
        values = np.concatenate([np.asarray(value) * scales.get(key, 1.) for key, value in terms.items()])
        if role == "teacher":
            return (values,)
        # Isaac Lab flattens each term's five samples before concatenation.
        states = history(self.states, values)
        obs = np.concatenate([a.ravel() for a in np.split(states, [3, 6, 9, 38, 67], axis=1)])
        if role == "student":
            return obs, history(self.frames, self.depth() / 3).ravel()
        return (obs,)

    def step(self, action):
        if action.shape != (29,) or not np.isfinite(action).all():
            raise ValueError("Expected 29 finite actions")
        self.last = action.copy()
        target = self.offset + self.scale * action
        for _ in range(round(DT / self.m.opt.timestep)):
            torque = self.kp * (target - self.d.qpos[self.q]) - self.kd * self.d.qvel[self.v]
            self.d.ctrl[self.motor] = torque.clip(-self.limit, self.limit)
            mj.mj_step(self.m, self.d)
        mj.mj_forward(self.m, self.d)
        if not np.isfinite(self.d.qpos).all() or any(w.number for w in self.d.warning):
            raise RuntimeError(f"MuJoCo simulation warning at t={self.d.time:.3f}")
