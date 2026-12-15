import gymnasium as gym
from bilnd_depth_lab import TASKS

for task, role in TASKS.items():
    print(role, task, gym.spec(task).kwargs)
