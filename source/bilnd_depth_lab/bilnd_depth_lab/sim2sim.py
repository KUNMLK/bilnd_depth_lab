"""CPU MuJoCo evaluation for the three G1 policies. No Isaac Sim or DDS."""
import json
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
import torch

from . import course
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
GROUND = np.array([0, 0, 1, 0, 0, 0], dtype=np.uint8)
DT = .02


def policy_order(path, names=None):
    if names is None and not path.is_file():
        print("Using Unitree G1 29-DoF default Isaac joint order")
        return ISAAC_TO_SDK
    if names is None:
        names = json.loads(path.read_text())
    if sorted(names) != sorted(SDK):
        raise ValueError(f"Expected all 29 G1 joint names in {path}")
    return [SDK.index(name) for name in names]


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


def camera_rays():
    v, u = np.indices((38, 64))
    rays = np.stack((np.ones_like(u), (31.5-u)/32, (18.5-v)/32), axis=-1).reshape(-1, 3)
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    c, s = np.cos(np.deg2rad(48)), np.sin(np.deg2rad(48))
    return rays @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]]), rays[:, 0]


RAYS, FORWARD = camera_rays()
GRID = np.stack(np.meshgrid(np.arange(-8, 9), np.arange(-5, 6)), axis=-1).reshape(-1, 2) * .1


def history(buffer, sample):
    if not buffer:
        buffer.extend([sample] * buffer.maxlen)
    else:
        buffer.append(sample)
    return np.stack(buffer)


class Simulation:
    def __init__(self, model, order):
        self.m = model
        self.d = mj.MjData(model)
        joints = [model.joint(SDK[i]).id for i in order]
        self.q = model.jnt_qposadr[joints]
        self.v = model.jnt_dofadr[joints]
        motors = model.actuator_trnid[:, 0].tolist()
        self.motor = np.array([motors.index(j) for j in joints])
        self.home, self.kp, self.kd = HOME[order], KP[order], KD[order]
        self.limit = np.minimum(LIMIT[order], model.actuator_ctrlrange[self.motor, 1])
        self.d.qpos[2] = .8
        self.d.qpos[self.q] = self.home
        self.last = np.zeros(29)
        self.states, self.frames = deque(maxlen=5), deque(maxlen=3)
        mj.mj_forward(model, self.d)

    def depth(self):
        torso = self.d.body("torso_link")
        rotation = torso.xmat.reshape(3, 3)
        origin = torso.xpos + rotation @ [.0576, 0, .4299]
        directions = (RAYS @ rotation.T).ravel()
        distances = np.empty(len(RAYS))
        ids = np.empty(len(RAYS), dtype=np.int32)
        mj.mj_multiRay(self.m, self.d, origin, directions, GROUND, True, -1,
                       ids, distances, None, len(RAYS), 6.)
        return np.where(ids < 0, 3., distances * FORWARD).clip(0, 3)

    def heights(self):
        torso = self.d.body("torso_link")
        w, x, y, z = torso.xquat
        yaw = np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
        c, s = np.cos(yaw), np.sin(yaw)
        points = GRID @ np.array([[c, s], [-s, c]]) + torso.xpos[:2]
        start = torso.xpos[2] + 20
        down, hit = np.array([0., 0., -1.]), np.empty(1, np.int32)
        distances = np.array([mj.mj_ray(self.m, self.d, np.array([px, py, start]), down,
                                         GROUND, True, -1, hit) for px, py in points])
        return (self.d.qpos[2] - start + distances - .78).clip(-1, 1)

    def observe(self, role, cmd):
        d = self.d
        rot = d.body("pelvis").xmat.reshape(3, 3)
        terms = (d.qvel[3:6] * .2, -rot[2], cmd, d.qpos[self.q] - self.home,
                 d.qvel[self.v] * .05, self.last)
        if role == "teacher":
            return (np.concatenate((rot.T @ d.qvel[:3], *terms, self.heights())),)
        # Isaac Lab flattens each term's five samples before concatenation.
        states = history(self.states, np.concatenate(terms))
        obs = np.concatenate([a.ravel() for a in np.split(states, [3, 6, 9, 38, 67], axis=1)])
        if role == "student":
            return obs, history(self.frames, self.depth() / 3).ravel()
        return (obs,)

    def step(self, action):
        if action.shape != (29,) or not np.isfinite(action).all():
            raise ValueError("Expected 29 finite actions")
        self.last = action.copy()
        target = self.home + .25 * action
        for _ in range(round(DT / self.m.opt.timestep)):
            torque = self.kp * (target - self.d.qpos[self.q]) - self.kd * self.d.qvel[self.v]
            self.d.ctrl[self.motor] = torque.clip(-self.limit, self.limit)
            mj.mj_step(self.m, self.d)
        mj.mj_forward(self.m, self.d)
        if not np.isfinite(self.d.qpos).all() or any(w.number for w in self.d.warning):
            raise RuntimeError(f"MuJoCo simulation warning at t={self.d.time:.3f}")


def load_policy(role, path):
    metadata = path.with_name("joint_names.json")
    if role != "student":
        return load_actor(path, 286 if role == "teacher" else 480, "cpu"), policy_order(metadata)
    state = torch.load(path, map_location="cpu", weights_only=False)
    if "student" not in state:
        raise ValueError("Expected a distilled student checkpoint")
    student = DepthStudent()
    student.load_state_dict(state["student"])
    return student.eval(), policy_order(metadata, state.get("joints"))
