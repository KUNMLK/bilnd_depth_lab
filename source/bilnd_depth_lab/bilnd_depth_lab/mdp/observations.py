# Adapted for bilnd_depth_lab from Unitree RL Lab. See NOTICE for changes and attribution.
from __future__ import annotations

import torch
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def gait_phase(env: ManagerBasedRLEnv, period: float) -> torch.Tensor:
    if not hasattr(env, "episode_length_buf"):
        env.episode_length_buf = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)

    global_phase = (env.episode_length_buf * env.step_dt) % period / period

    phase = torch.zeros(env.num_envs, 2, device=env.device)
    phase[:, 0] = torch.sin(global_phase * torch.pi * 2.0)
    phase[:, 1] = torch.cos(global_phase * torch.pi * 2.0)
    return phase


def terrain_profile(env: ManagerBasedRLEnv) -> torch.Tensor:
    robot = env.scene["robot"]
    dz = robot.data.root_pos_w[:, 2:3] - env.scene["height_scanner"].data.ray_hits_w[..., 2]
    return torch.nan_to_num(dz - 0.78, nan=0.0).clamp(-1., 1.)


def depth_frame(env: ManagerBasedRLEnv) -> torch.Tensor:
    frame = env.scene["depth_camera"].data.output["distance_to_image_plane"]
    return torch.nan_to_num(frame.flatten(1), nan=3., posinf=3., neginf=0.).clamp(0., 3.) / 3.


def ground_z(env: ManagerBasedRLEnv) -> torch.Tensor:
    hits = env.scene["height_scanner"].data.ray_hits_w[..., 2]
    center = hits[:, hits.shape[1] // 2]
    # Keep actual pit depths in terrain_profile, but avoid rewarding a dive
    # when the torso crosses a void between two supporting surfaces.
    near = hits.reshape(-1, 11, 17)[:, 2:9, 5:12].flatten(1)
    upper = torch.where(torch.isfinite(near), near, -torch.inf).amax(dim=1)
    ref = torch.where((upper - center > 0.65) | ~torch.isfinite(center), upper, center)
    return torch.where(torch.isfinite(ref), ref, env.scene.env_origins[:, 2])


def height_error(env: ManagerBasedRLEnv, target_height: float) -> torch.Tensor:
    return (env.scene["robot"].data.root_pos_w[:, 2] - ground_z(env) - target_height).square()


def fallen(env: ManagerBasedRLEnv, minimum_height: float) -> torch.Tensor:
    return env.scene["robot"].data.root_pos_w[:, 2] - ground_z(env) < minimum_height
