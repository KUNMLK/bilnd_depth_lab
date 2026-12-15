"""Online imitation with per-environment teacher mixing and mirrored samples."""
from collections import defaultdict, deque
import time

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
from .models import DepthStudent, Mirror, load_actor


def update(model, opt, samples, mirror, batch_size=512):
    p, d, y = [torch.cat(items) for items in zip(*samples)]
    model.train()
    losses = []
    for _ in range(2):
        for ids in torch.randperm(len(p), device=p.device).split(batch_size):
            batch = p[ids], d[ids], y[ids]
            if mirror is not None:
                batch = tuple(torch.cat(pair) for pair in zip(batch, mirror(*batch)))
            x, frames, target = batch
            loss = torch.nn.functional.mse_loss(model(x, frames), target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
    return torch.stack(losses).mean().item()


def _duration(seconds):
    hours, remainder = divmod(int(seconds), 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


class DistillationLog:
    """RSL-RL style summaries for the custom online imitation loop."""

    def __init__(self, writer, num_envs, start, iterations):
        self.writer = writer
        self.start = start
        self.end = start + iterations
        self.started = time.perf_counter()
        self.steps = 0
        self.returns = np.zeros(num_envs)
        self.lengths = np.zeros(num_envs, dtype=np.int64)
        self.completed = deque(maxlen=100)
        self.rollout = []

    def record(self, reward, done, info):
        # Isaac Lab reuses its reward buffer and replaces extras["log"] on reset.
        # Copy step data now but transfer the whole rollout to the CPU only once.
        self.rollout.append((reward.detach().reshape(-1).clone(), done.detach().reshape(-1).clone(),
                             info.get("log") or info.get("episode") or {}))

    def _summarize(self):
        rewards, dones, logs = zip(*self.rollout)
        self.rollout.clear()
        rewards = torch.stack(rewards).cpu().numpy()
        dones = torch.stack(dones).bool().cpu().numpy()
        self.steps += rewards.size
        terms = defaultdict(list)
        for r, done, log in zip(rewards, dones, logs):
            self.returns += r
            self.lengths += 1
            if not done.any():
                continue  # Ignore stale reset metrics on ordinary steps.
            self.completed.extend(zip(self.returns[done], self.lengths[done]))
            self.returns[done] = 0
            self.lengths[done] = 0
            for key, value in log.items():
                if key != "Curriculum/terrain_levels":
                    terms[key].append(torch.as_tensor(value, dtype=torch.float32).mean().item())
        return float(rewards.mean()), {k: sum(v) / len(v) for k, v in terms.items()}

    def write(self, i, loss, beta, lr, terrain, collection, learning):
        duration = collection + learning
        fps = int(len(self.rollout) * len(self.returns) / max(duration, 1e-9))
        step_reward, terms = self._summarize()
        if terrain is not None:
            terms["Curriculum/terrain_levels"] = terrain.terrain_levels.float().mean().item()
        metrics = {
            "Loss/imitation_mse": loss, "Loss/behavior": loss, "Loss/learning_rate": lr,
            "Train/teacher_probability": beta, "Train/student_probability": 1. - beta,
            "Train/step_reward": step_reward, "Perf/total_fps": fps,
            "Perf/collection time": collection, "Perf/learning_time": learning,
        }
        lines = ["#" * 80, f"Learning iteration {i + 1}/{self.end}".center(80), ""]

        def line(label, value):
            lines.append(f"{label + ':':>35} {value}")

        line("Computation", f"{fps} steps/s (collection: {collection:.3f}s, learning {learning:.3f}s)")
        line("Mean behavior loss (MSE)", f"{loss:.6f}")
        line("Learning rate", f"{lr:.6g}")
        line("Teacher probability", f"{beta:.3f}")
        line("Student probability", f"{1. - beta:.3f}")
        line("Mean step reward", f"{step_reward:.5f}")
        if self.completed:
            mean_return, mean_length = np.mean(self.completed, axis=0)
            metrics["Train/mean_reward"] = mean_return
            metrics["Train/mean_episode_length"] = mean_length
            line("Mean reward", f"{mean_return:.2f}")
            line("Mean episode length", f"{mean_length:.2f}")
        for key, value in terms.items():
            metrics[key if "/" in key else "Episode/" + key] = value
            line(key, f"{value:.4f}")
        for tag, value in metrics.items():
            self.writer.add_scalar(tag, value, i)
        elapsed = time.perf_counter() - self.started
        eta = elapsed / (i + 1 - self.start) * (self.end - i - 1)
        lines.append("-" * 80)
        line("Total timesteps", self.steps)
        line("Iteration time", f"{duration:.2f}s")
        line("Time elapsed", _duration(elapsed))
        line("ETA", _duration(eta))
        print("\n".join(lines), flush=True)


def train_student(env, args, log):
    device = env.device
    p, info = env.get_observations()
    obs = info["observations"]
    names = list(env.unwrapped.scene["robot"].joint_names)
    teacher = load_actor(args.teacher_checkpoint, obs["teacher"].shape[1], device)
    model = DepthStudent().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    mirror = None if args.no_mirror else Mirror(names, device)
    start = 0
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        if ck["joints"] != names:
            raise ValueError("Student joint order mismatch")
        model.load_state_dict(ck["student"])
        opt.load_state_dict(ck["optimizer"])
        start = ck["iteration"]
    with SummaryWriter(str(log)) as writer:
        stats = DistillationLog(writer, p.shape[0], start, args.max_iterations)
        for i in range(start, start + args.max_iterations):
            beta = max(0., 1. - i / max(1, args.mix_steps)) if args.mix_steps else 0.
            samples = []
            before = time.perf_counter()
            model.eval()
            with torch.no_grad():
                for _ in range(24):
                    d = obs["depth"]
                    target = teacher(obs["teacher"])
                    samples.append((p.clone(), d.clone(), target.clone()))
                    use_teacher = torch.rand(len(p), 1, device=device) < beta
                    act = torch.where(use_teacher, target, model(p, d))
                    p, reward, done, info = env.step(act)
                    stats.record(reward, done, info)
                    obs = info["observations"]
            if p.is_cuda:
                torch.cuda.synchronize(p.device)
            collected = time.perf_counter()
            loss = update(model, opt, samples, mirror)
            learned = time.perf_counter()
            stats.write(i, loss, beta, opt.param_groups[0]["lr"], getattr(env.unwrapped.scene, "terrain", None),
                        collected - before, learned - collected)
            if (i+1) % 100 == 0 or i+1 == start + args.max_iterations:
                torch.save(dict(student=model.state_dict(), optimizer=opt.state_dict(),
                                iteration=i+1, joints=names, teacher=str(args.teacher_checkpoint)),
                           log / f"student_{i+1}.pt")
