import argparse
import json
import sys
import traceback
from datetime import datetime
from pathlib import Path


def main(mode):
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--num_envs", type=int)
    parser.add_argument("--terrain", default="mixed", help="mixed, a terrain key, or course (play only)")
    parser.add_argument("--level", type=int, choices=range(9), help="Fixed terrain row for check/play")
    parser.add_argument("--seed", type=int, default=42)
    if mode == "train":
        parser.add_argument("--max_iterations", type=int, default=5000)
        parser.add_argument("--teacher_checkpoint", type=Path)
        parser.add_argument("--resume", type=Path)
        parser.add_argument("--checkpoint_out", type=Path, help="Write final PPO checkpoint path to this text file")
        parser.add_argument("--mix_steps", type=int, default=500,
                            help="Iterations to decay teacher control from 1 to 0")
        parser.add_argument("--no_mirror", action="store_true")
    elif mode == "play":
        parser.add_argument("--checkpoint", type=Path, required=True)
        parser.add_argument("--steps", type=int, help="Default: 1000, automatic on course")
        parser.add_argument("--course_dir", type=Path, help="Output directory for course videos and results")
        parser.add_argument("--vx", type=float, help="Constant forward command in m/s, zero lateral and yaw")
        parser.add_argument("--video", action="store_true")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if mode == "play":
        if args.steps is not None and args.steps < 1:
            parser.error("--steps must be positive")
        if args.terrain == "course":
            if args.num_envs not in (None, 1):
                parser.error("Course playback requires --num_envs 1")
            args.num_envs = 1
            args.video = True
            args.vx = 0.5 if args.vx is None else args.vx
            args.level = 5 if args.level is None else args.level
        else:
            if args.course_dir:
                parser.error("--course_dir requires --terrain course")
            args.steps = args.steps or 1000
    if args.num_envs is not None and args.num_envs < 1:
        parser.error("num_envs must be positive")
    if mode == "train" and (args.max_iterations < 1 or args.mix_steps < 0):
        parser.error("Expected positive iterations and non-negative mix_steps")
    for key in ("teacher_checkpoint", "resume", "checkpoint"):
        value = getattr(args, key, None)
        if value and not value.is_file():
            parser.error(f"Missing {key}: {value}")
    if getattr(args, "video", False):
        args.enable_cameras = True
    launcher = AppLauncher(args)
    try:
        run(mode, args, launcher.app)
    except Exception as exc:
        # Kit may exit the process during close(), before Python prints the traceback.
        sys.stdout.flush()
        print(f"\n========== {mode.upper()} ERROR ==========", file=sys.stderr)
        traceback.print_exc()
        sys.stderr.flush()
        # Avoid a duplicate traceback if close() returns normally.
        raise SystemExit(1) from exc
    finally:
        launcher.app.close()


def run(mode, args, app):
    if mode == "play" and args.terrain == "course":
        from play_depth import run as record_course
        return record_course(args, app)

    import gymnasium as gym
    import torch
    from isaaclab_tasks.utils import parse_env_cfg, load_cfg_from_registry
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from bilnd_depth_lab import TASKS
    from bilnd_depth_lab.models import DepthStudent, load_actor

    role = TASKS.get(args.task)
    if role is None:
        raise ValueError(f"Choose one of {list(TASKS)}")
    if mode == "train" and (role == "Student") != bool(args.teacher_checkpoint):
        raise ValueError("Only Student training requires --teacher_checkpoint <Teacher PPO .pt>")
    count = args.num_envs or (None if mode == "train" else 8)
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=count)
    cfg.seed = args.seed
    generator = cfg.scene.terrain.terrain_generator
    generator.seed = args.seed
    from bilnd_depth_lab.walking import select_terrain
    select_terrain(generator, args.terrain)
    if args.level is not None:
        if mode == "train":
            raise ValueError("--level is only for check/play")
        generator.num_rows = 1
        generator.difficulty_range = (args.level / 9, (args.level + 1) / 9)
        cfg.scene.terrain.max_init_terrain_level = 0
    from bilnd_depth_lab.assets.robots.unitree import validate_urdf
    validate_urdf(cfg.scene.robot.spawn.asset_path, cfg.scene.robot.joint_sdk_names)
    if mode != "train":
        cfg.commands.base_velocity.ranges = cfg.commands.base_velocity.limit_ranges.copy()
        cfg.curriculum.lin_vel_cmd_levels = None
        cfg.events.push_robot = None
        if mode == "play" and role == "Student":
            cfg.observations.teacher = None
    if mode == "play" and args.vx is not None:
        cmd = cfg.commands.base_velocity
        cmd.rel_standing_envs = 0.0
        cmd.ranges.lin_vel_x = (args.vx, args.vx)
        cmd.ranges.lin_vel_y = cmd.ranges.ang_vel_z = (0.0, 0.0)
        cfg.events.reset_base.params["pose_range"] = {k: (0., 0.) for k in ("x", "y", "yaw")}
        cfg.observations.policy.enable_corruption = False
    record = mode == "play" and args.video
    writer = None
    if record:
        import imageio.v2 as imageio
        cfg.viewer.origin_type = "asset_root"
        cfg.viewer.asset_name = "robot"
        cfg.viewer.env_index = 0
        cfg.viewer.resolution = (1280, 720)
        cfg.viewer.eye, cfg.viewer.lookat = (3., 3., 1.8), (0., 0., 0.)
    torch.manual_seed(args.seed)
    env = RslRlVecEnvWrapper(gym.make(args.task, cfg=cfg, render_mode="rgb_array" if record else None))
    try:
        p, info = env.reset()
        obs = info["observations"]
        print("Observation shapes", {k: tuple(v.shape) for k, v in obs.items()})
        if env.num_actions != 29 or p.shape[1] != (286 if role == "Teacher" else 480):
            raise ValueError("Unexpected robot or observation configuration")
        if role == "Student" and obs["depth"].shape[1] != 7296:
            raise ValueError("Expected three 38x64 frames")
        if mode == "train":
            log = Path("logs/rsl_rl") / ("g1_" + role.lower()) / datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
            log.mkdir(parents=True)
            (log / "args.json").write_text(json.dumps(vars(args), indent=2, default=str))
            names = list(env.unwrapped.scene["robot"].joint_names)
            (log / "joint_names.json").write_text(json.dumps(names, indent=2))
            from bilnd_depth_lab.deployment import training_config, export_bundle
            config = training_config(env.unwrapped, role.lower())
            (log / "deployment.json").write_text(json.dumps(config, indent=2))
            from isaaclab.utils.io import dump_yaml
            dump_yaml(str(log / "env.yaml"), cfg)
            if role == "Student":
                from bilnd_depth_lab.distill import train_student
                train_student(env, args, log)
                final = max(log.glob("student_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))
            else:
                from rsl_rl.runners import OnPolicyRunner
                agent = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
                agent.seed, agent.device, agent.max_iterations = args.seed, args.device, args.max_iterations
                if args.no_mirror:
                    agent.algorithm.symmetry_cfg = None
                dump_yaml(str(log / "agent.yaml"), agent)
                runner = OnPolicyRunner(env, agent.to_dict(), log_dir=str(log), device=env.device)
                if args.resume:
                    runner.load(str(args.resume))
                    runner.current_learning_iteration += 1
                    env.unwrapped._g1_resume_steps = runner.current_learning_iteration * agent.num_steps_per_env
                    env.reset()
                runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)
                final = log / f"model_{runner.current_learning_iteration}.pt"
                if args.checkpoint_out:
                    if not final.is_file():
                        raise FileNotFoundError(final)
                    args.checkpoint_out.write_text(str(final.resolve()))
            print("Saved", log.resolve(), flush=True)
            try:
                export_bundle(role.lower(), final)
            except Exception:
                traceback.print_exc()
                print(f"ONNX export failed. Checkpoint retained. Install requirements-deploy.txt and retry "
                      f"with bash bilnd_depth_lab.sh export --role {role.lower()} --checkpoint {final}", flush=True)
            return
        if role == "Student":
            actor = DepthStudent().to(env.device).eval()
            if mode == "play":
                ck = torch.load(args.checkpoint, map_location=env.device, weights_only=False)
                if ck["joints"] != list(env.unwrapped.scene["robot"].joint_names):
                    raise ValueError("Student joint order mismatch")
                actor.load_state_dict(ck["student"])
        elif mode == "play":
            actor = load_actor(args.checkpoint, p.shape[1], env.device)
        if record:
            video_path = args.checkpoint.parent / f"{args.task}_{args.terrain}_level{args.level}_{datetime.now():%Y%m%d_%H%M%S_%f}.mp4"
            writer = imageio.get_writer(str(video_path), fps=round(1 / env.unwrapped.step_dt),
                                        codec="libx264", quality=8)
        with torch.no_grad():
            for i in range(getattr(args, "steps", 10)):
                if not app.is_running():
                    break
                if role == "Student":
                    action = actor(p, obs["depth"])
                elif mode == "play":
                    action = actor(p)
                else:
                    action = p.new_zeros(len(p), 29)
                p, reward, done, info = env.step(action)
                if writer is not None:
                    writer.append_data(env.unwrapped.render())
                if mode == "play" and (i % 50 == 0 or done[0].item()):
                    scene = env.unwrapped.scene
                    robot = scene["robot"].data
                    cmd = env.unwrapped.command_manager.get_command("base_velocity")[0, 0]
                    x = robot.root_pos_w[0, 0] - scene.env_origins[0, 0]
                    print(f"Step={i} Cmd={cmd.item():.3f} Actual={robot.root_lin_vel_b[0,0].item():.3f} "
                          f"X={x.item():.3f} Done={done[0].item()}", flush=True)
                obs = info["observations"]
                if mode == "check":
                    for x in [action, reward, *obs.values()]:
                        if not torch.isfinite(x).all():
                            raise RuntimeError("Non-finite observation, action or reward")
                if i % 100 == 0:
                    print(f"step {i} mean reward {reward.mean().item():.5f}")
            if mode == "check":
                if i != 9:
                    raise RuntimeError("Simulation closed early")
                if role == "Student":
                    frame = obs["depth"][:, -2432:]
                    print("Depth min/max", frame.min().item(), frame.max().item())
                    if frame.std() < 1e-5 or obs["teacher"].shape[1] != 286:
                        raise RuntimeError("Check camera rays and teacher observations")
                print("PASS", args.task)
    finally:
        try:
            if writer is not None:
                writer.close()
                print("Video saved", video_path.resolve(), flush=True)
        finally:
            env.close()
