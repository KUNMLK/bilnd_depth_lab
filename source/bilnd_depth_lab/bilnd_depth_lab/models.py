"""Deterministic actors and checkpoint interchange with RSL-RL 2.3.3."""
import torch
from torch import nn
from rsl_rl.modules import EmpiricalNormalization


def mlp(n):
    return nn.Sequential(nn.Linear(n, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(),
                         nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 29))


def load_actor(path, n, device):
    data = torch.load(path, map_location=device, weights_only=False)
    if "model_state_dict" not in data:
        raise ValueError("Expected a PPO checkpoint")
    state = {k[6:]: v for k, v in data["model_state_dict"].items() if k.startswith("actor.")}
    if state["0.weight"].shape[1] != n:
        raise ValueError(f"Wrong PPO role or observation width, expected {n}")
    actor = mlp(n).to(device)
    actor.load_state_dict(state, strict=True)
    return actor.requires_grad_(False).eval()


class DepthStudent(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = EmpiricalNormalization(480)
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 16, 5, 2, 2), nn.ReLU(),
            nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, 2, 1), nn.ReLU(), nn.Flatten(),
        )
        self.head = mlp(480 + 32 * 5 * 8)

    def forward(self, proprio, depth):
        features = self.cnn(depth.reshape(proprio.shape[0], 3, 38, 64))
        return self.head(torch.cat((self.norm(proprio), features), dim=1))


class Mirror:
    """G1 sagittal reflection for term-major histories, using simulator joint order."""
    def __init__(self, names, device):
        def opposite(name):
            if name.startswith("left_"):
                return "right_" + name[5:]
            if name.startswith("right_"):
                return "left_" + name[6:]
            return name
        self.idx = torch.tensor([names.index(opposite(n)) for n in names], device=device)
        self.sign = torch.tensor([-1. if "roll" in n or "yaw" in n else 1. for n in names], device=device)
        self.axes = torch.tensor([[-1., 1., -1.], [1., -1., 1.], [1., -1., -1.]], device=device)

    def joints(self, x):
        return x[..., self.idx] * self.sign

    def proprio(self, p):
        axes = p[:, :45].reshape(-1, 3, 5, 3) * self.axes[:, None, :]
        q = self.joints(p[:, 45:].reshape(-1, 3, 5, 29))
        return torch.cat((axes.flatten(1), q.flatten(1)), 1)

    def privileged(self, obs):
        # Linear velocity is a polar vector, like projected gravity.
        linear = obs[:, :3] * self.axes[1]
        axes = obs[:, 3:12].reshape(-1, 3, 3) * self.axes
        joints = self.joints(obs[:, 12:99].reshape(-1, 3, 29))
        # GridPatternCfg(ordering="xy") stores rows of constant y, x varies fastest.
        terrain = obs[:, 99:].reshape(-1, 11, 17).flip(1)
        return torch.cat((linear, axes.flatten(1), joints.flatten(1), terrain.flatten(1)), 1)

    def __call__(self, p, d, target):
        pm = self.proprio(p)
        dm = d.reshape(-1, 3, 38, 64).flip(-1).flatten(1)
        return pm, dm, self.joints(target)


def augment_ppo(env, obs=None, actions=None, obs_type="policy"):
    """RSL-RL 2.3.3 calls this separately for policy, critic and action means."""
    base = env.unwrapped
    mirror = getattr(base, "_g1_ppo_mirror", None)
    if mirror is None:
        names = list(base.scene["robot"].joint_names)
        if len(names) != 29:
            raise ValueError("Expected 29 G1 joints")
        mirror = base._g1_ppo_mirror = Mirror(names, env.device)
    if obs is not None:
        if obs_type == "policy" and obs.shape[-1] == 480:
            reflected = mirror.proprio(obs)
        elif obs_type in ("policy", "critic") and obs.shape[-1] == 286:
            reflected = mirror.privileged(obs)
        else:
            raise ValueError(f"Unsupported G1 {obs_type} shape {obs.shape}")
        obs = torch.cat((obs, reflected))
    if actions is not None:
        actions = torch.cat((actions, mirror.joints(actions)))
    return obs, actions
