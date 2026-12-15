# Adapted for bilnd_depth_lab from Unitree RL Lab. See NOTICE for changes and attribution.
from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def lin_vel_cmd_levels(env: ManagerBasedRLEnv, env_ids: Sequence[int]) -> torch.Tensor:
    """Expand the command envelope on resets, independently of reset batch size."""
    from ..walking import command_bounds
    cfg = env.command_manager.get_term("base_velocity").cfg
    steps = env.common_step_counter + getattr(env, "_g1_resume_steps", 0)
    cfg.ranges.lin_vel_x, cfg.ranges.lin_vel_y = command_bounds(
        steps, cfg.limit_ranges.lin_vel_x, cfg.limit_ranges.lin_vel_y
    )
    return torch.tensor(cfg.ranges.lin_vel_x[1], device=env.device)
