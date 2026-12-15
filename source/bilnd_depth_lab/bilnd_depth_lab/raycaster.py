"""MuJoCo terrain-only sensors for G1. See NOTICE for upstream references."""
from dataclasses import dataclass

import mujoco as mj
import numpy as np

GROUND = np.array([0, 0, 1, 0, 0, 0], dtype=np.uint8)


def camera_rays():
    v, u = np.indices((38, 64))
    rays = np.stack((np.ones_like(u), (31.5-u)/32, (18.5-v)/32), axis=-1).reshape(-1, 3)
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    c, s = np.cos(np.deg2rad(48)), np.sin(np.deg2rad(48))
    return rays @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]]), rays[:, 0]


RAYS, FORWARD = camera_rays()
GRID = np.stack(np.meshgrid(np.arange(-8, 9), np.arange(-5, 6)), axis=-1).reshape(-1, 2) * .1


@dataclass(frozen=True)
class DepthNoise:
    gaussian: float = 0.0   # Standard deviation in metres
    uniform: float = 0.0    # Symmetric half-width in metres
    dropout: float = 0.0    # Independent pixel loss probability

    def __post_init__(self):
        if (not np.isfinite([self.gaussian, self.uniform, self.dropout]).all()
                or min(self.gaussian, self.uniform) < 0 or not 0 <= self.dropout <= 1):
            raise ValueError("Use finite nonnegative noise and dropout in [0, 1]")

    def apply(self, clean, valid, rng):
        # Python adaptation of the additive noise + pixel loss in RayNoise1.
        depth = clean.copy()
        if self.gaussian:
            depth[valid] += rng.normal(0, self.gaussian, valid.sum())
        if self.uniform:
            depth[valid] += rng.uniform(-self.uniform, self.uniform, valid.sum())
        lost = valid & (rng.random(clean.shape) < self.dropout) if self.dropout else np.zeros_like(valid)
        depth[lost] = 0.
        return depth.clip(0, 3), lost


@dataclass
class Camera:
    origin: np.ndarray
    pos_w: np.ndarray
    pos_b: np.ndarray
    valid: np.ndarray
    clean: np.ndarray
    depth: np.ndarray
    lost: np.ndarray


@dataclass
class Scan:
    pos_w: np.ndarray
    pos_b: np.ndarray
    valid: np.ndarray
    profile: np.ndarray


class RayCaster:
    """Keep the exact pre-action samples used by the controller for display and logging."""
    def __init__(self, model, data, noise=None, seed=42):
        self.model, self.data = model, data
        self.noise = noise or DepthNoise()
        self.rng = np.random.default_rng(seed)
        self.image = self.grid = None

    def camera(self):
        torso = self.data.body("torso_link")
        rotation = torso.xmat.reshape(3, 3)
        origin = torso.xpos + rotation @ [.0576, 0, .4299]
        directions = RAYS @ rotation.T
        distances = np.empty(len(RAYS))
        ids = np.empty(len(RAYS), dtype=np.int32)
        mj.mj_multiRay(self.model, self.data, origin, directions.ravel(), GROUND, True, -1,
                       ids, distances, None, len(RAYS), 6.)
        axial = distances * FORWARD
        valid = (ids >= 0) & (axial >= 0) & (axial <= 3.)
        clean = np.where(valid, axial, 3.).reshape(38, 64)
        xyz = np.where(valid[:, None], origin + distances[:, None] * directions, np.nan)
        # Camera coordinates: x forward, y left, z up. Depth is x, not slant range.
        v, u = np.indices(clean.shape)
        local = np.stack([clean, clean * (31.5-u)/32, clean * (18.5-v)/32], axis=-1)
        valid = valid.reshape(clean.shape)
        local[~valid] = np.nan
        depth, lost = self.noise.apply(clean, valid, self.rng)
        self.image = Camera(origin, xyz.reshape(38, 64, 3), local, valid, clean, depth, lost)
        return self.image

    def scan(self):
        torso = self.data.body("torso_link")
        w, x, y, z = torso.xquat
        yaw = np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
        c, s = np.cos(yaw), np.sin(yaw)
        points = GRID @ np.array([[c, s], [-s, c]]) + torso.xpos[:2]
        start = torso.xpos[2] + 20
        down, hit = np.array([0., 0., -1.]), np.empty(1, np.int32)
        dist = np.array([mj.mj_ray(self.model, self.data, np.array([px, py, start]), down,
                                   GROUND, True, -1, hit) for px, py in points])
        valid = dist >= 0
        xyz = np.column_stack((points, start - dist))
        xyz[~valid] = np.nan
        local = np.column_stack((GRID, xyz[:, 2] - torso.xpos[2]))
        local[~valid] = np.nan
        # Preserve the old Teacher convention, including -1 for a missed ray.
        profile = (self.data.qpos[2] - start + dist - .78).clip(-1, 1)
        self.grid = Scan(xyz.reshape(11, 17, 3), local.reshape(11, 17, 3),
                         valid.reshape(11, 17), profile.reshape(11, 17))
        return self.grid

    def save(self, path):
        fields = dict(time_s=self.data.time, qpos=self.data.qpos)
        for name, sample in (("scan", self.grid), ("camera", self.image)):
            if sample is not None:
                fields.update({f"{name}_{key}": value for key, value in vars(sample).items()})
        np.savez_compressed(path, **fields)

    def draw(self, scene, heightmap, rays):
        """Append visual-only markers to a fresh renderer scene or empty viewer user scene."""
        if heightmap:
            for point, h in zip(self.grid.pos_w[self.grid.valid], self.grid.profile[self.grid.valid]):
                if scene.ngeom >= scene.maxgeom:
                    return
                t = float(np.clip(.5 - h, 0, 1))
                color = [max(0, 2*t-1), 1-abs(2*t-1), max(0, 1-2*t), 1]
                mj.mjv_initGeom(scene.geoms[scene.ngeom], mj.mjtGeom.mjGEOM_SPHERE,
                               np.full(3, .013), point + [0, 0, .014], np.eye(3).ravel(), np.array(color, np.float32))
                scene.ngeom += 1
        if rays:
            for point in self.image.pos_w[3::8, 3::8].reshape(-1, 3):
                if not np.isfinite(point).all() or scene.ngeom >= scene.maxgeom:
                    continue
                geom = scene.geoms[scene.ngeom]
                mj.mjv_initGeom(geom, mj.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3),
                               np.eye(3).ravel(), np.array([.1, .85, 1., .5], np.float32))
                mj.mjv_connector(geom, mj.mjtGeom.mjGEOM_LINE, 1., self.image.origin, point)
                scene.ngeom += 1
