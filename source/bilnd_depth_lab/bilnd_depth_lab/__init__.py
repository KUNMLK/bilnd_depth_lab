"""Native G1 Gymnasium tasks. Import after launching Isaac Sim."""
import gymnasium as gym

TASKS = {
    "G1-Blind-Velocity-v0": "Blind",
    "G1-Teacher-Velocity-v0": "Teacher",
    "G1-Depth-Student-Velocity-v0": "Student",
}
for task_id, role in TASKS.items():
    options = {"env_cfg_entry_point": f"{__name__}.env:{role}Cfg"}
    if role != "Student":
        options["rsl_rl_cfg_entry_point"] = f"{__name__}.ppo:{role}RunnerCfg"
    gym.register(id=task_id, entry_point="isaaclab.envs:ManagerBasedRLEnv",
                 disable_env_checker=True, kwargs=options)
