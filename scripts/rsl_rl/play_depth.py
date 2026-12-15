"""Student depth replay and shared course recorder for all three G1 policies."""
import csv
import argparse
from datetime import datetime
from pathlib import Path
import traceback


STUDENT_TASK = "G1-Depth-Student-Velocity-v0"


def depth_tile(depth):
    import numpy as np
    from matplotlib import colormaps
    from PIL import Image, ImageDraw
    raw = np.asarray(depth).reshape(38, 64)
    z = np.nan_to_num(raw, nan=3., posinf=3., neginf=0.).clip(0., 3.)
    lut = colormaps["turbo"]
    rgb = lut(z/3., bytes=True)[..., :3]
    tile = Image.new("RGB", (340, 258), "#101923")
    tile.paste(Image.fromarray(rgb).resize((320, 190), 0), (10, 28))
    bar = lut(np.linspace(0., 1., 320)[None, :], bytes=True)[..., :3]
    tile.paste(Image.fromarray(bar).resize((320, 8), 0), (10, 226))
    pen = ImageDraw.Draw(tile)
    label = "Student input / latest frame"
    pen.text((10, 7), "DEPTH   64 x 38   |   " + label, fill="white")
    for i in range(4):
        pen.text((10 + 99*i, 237), f"{i} m", fill="white")
    return np.array(tile)


def course_panel(role, x, elapsed, speed):
    import numpy as np
    from PIL import Image, ImageDraw
    from bilnd_depth_lab.course import FINISH, section

    tile = Image.new("RGB", (304, 72), "#101923")
    draw = ImageDraw.Draw(tile)
    draw.text((12, 8), f"{role}   /   {section(x)}", fill="#75e8cc")
    draw.text((12, 30), f"{x:5.2f} / {FINISH:.0f} m    {elapsed:5.1f} s    vx {speed:.2f} m/s", fill="white")
    draw.rectangle((12, 56, 292, 60), fill="#354354")
    draw.rectangle((12, 56, 12 + round(280 * np.clip(x / FINISH, 0, 1)), 60), fill="#75e8cc")
    return np.asarray(tile)


def save_result(path, args, role, outcome, distance, furthest, elapsed):
    summary = path.parent / "course_results.csv"
    row = dict(policy=role, level=args.level, seed=args.seed, command_mps=args.vx,
               status=outcome, last_x_m=round(distance, 3), max_x_m=round(furthest, 3),
               video_seconds=round(elapsed, 3), checkpoint=str(args.checkpoint.resolve()), video=path.name)
    with summary.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerow(row)
    print("Results", summary.resolve(), flush=True)


def run(args, app):
    import imageio.v2 as imageio
    import gymnasium as gym
    import torch
    from isaaclab_tasks.utils import parse_env_cfg
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from bilnd_depth_lab.walking import select_terrain
    from bilnd_depth_lab import TASKS
    from bilnd_depth_lab.models import DepthStudent, load_actor

    role = TASKS[args.task]
    student = role == "Student"
    if student:
        ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        if not isinstance(ck, dict) or not {"student", "joints"}.issubset(ck):
            raise ValueError("Expected a Depth Student checkpoint (student_*.pt)")
    elif args.terrain != "course":
        raise ValueError("Use play.py for ordinary PPO playback")
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=1)
    gen = cfg.scene.terrain.terrain_generator
    gen.seed = cfg.seed = args.seed
    course = args.terrain == "course"
    if not course:
        select_terrain(gen, args.terrain)
        gen.num_rows = 1
        gen.difficulty_range = (args.level/9, (args.level+1)/9)
    cfg.scene.terrain.max_init_terrain_level = 0
    cfg.curriculum.lin_vel_cmd_levels = None
    cfg.events.push_robot = None
    cfg.events.reset_base.params["pose_range"] = {k:(0., 0.) for k in ("x","y","yaw")}
    cfg.observations.policy.enable_corruption = False
    cmd = cfg.commands.base_velocity
    cmd.rel_standing_envs = 0.
    cmd.ranges.lin_vel_x = (args.vx, args.vx)
    cmd.ranges.lin_vel_y = cmd.ranges.ang_vel_z = (0., 0.)
    if student:
        cfg.observations.teacher = None
    cfg.viewer.origin_type = "asset_root"
    cfg.viewer.asset_name = "robot"
    cfg.viewer.env_index = 0
    cfg.viewer.resolution = (1280,720)
    cfg.viewer.eye, cfg.viewer.lookat = (3.,3.,1.8), (0.,0.,0.)
    if course:
        from bilnd_depth_lab.course import configure_course, result, section
        # Match physical initial conditions even when different sensors consume RNG draws.
        cfg.events.physics_material = None
        cfg.events.add_base_mass = None
        cfg.events.reset_robot_joints.params["velocity_range"] = (0., 0.)
        steps = configure_course(cfg, args.level, args.steps, args.vx)
    else:
        steps = args.steps or 1000
    torch.manual_seed(args.seed)
    env = RslRlVecEnvWrapper(gym.make(args.task, cfg=cfg, render_mode="rgb_array"))
    try:
        p, info = env.reset()
        scene = env.unwrapped.scene
        if student:
            if ck["joints"] != list(scene["robot"].joint_names):
                raise ValueError("Student joint order mismatch")
            if info["observations"]["depth"].shape != (1, 3 * 38 * 64):
                raise ValueError("Expected 3 x 38 x 64 Student depth history")
            actor = DepthStudent().to(env.device).eval()
            actor.load_state_dict(ck["student"])
        else:
            width = 286 if role == "Teacher" else 480
            if p.shape != (1, width):
                raise ValueError(f"Expected {width} {role} observations, got {p.shape}")
            actor = load_actor(args.checkpoint, width, env.device)
        folder = getattr(args, "course_dir", None) or args.checkpoint.parent
        folder.mkdir(parents=True, exist_ok=True)
        suffix = "_depth" if student else ""
        path = folder / f"{role}_{args.terrain}_L{args.level}{suffix}_{datetime.now():%Y%m%d_%H%M%S_%f}.mp4"
        env.unwrapped.render()
        if course:
            origin = scene.env_origins[0].clone()
            furthest, frames = 0., 0
            outcome, distance, last_section = "step limit", 0., None
            env.unwrapped.render()
        with torch.no_grad(), imageio.get_writer(str(path), fps=round(1/env.unwrapped.step_dt),
                                                 codec="libx264", quality=8) as writer:
            for i in range(steps):
                if not app.is_running():
                    if course:
                        outcome = "simulation closed"
                    break
                action = actor(p, info["observations"]["depth"]) if student else actor(p)
                p, _, done, info = env.step(action)
                if course and done[0].item():
                    # The returned observation already belongs to a new episode.
                    outcome = "episode terminated"
                    break
                frame = env.unwrapped.render().copy()
                if course:
                    distance, lateral, height = (scene["robot"].data.root_pos_w[0] - origin).tolist()
                    speed = scene["robot"].data.root_lin_vel_b[0, 0].item()
                    furthest = max(furthest, distance)
                    frames += 1
                    status = result(distance, lateral, height)
                    current = section(distance)
                    if current != last_section:
                        print(f"Course: {current} at x={distance:.2f} m", flush=True)
                        last_section = current
                    frame[16:88, 16:320, :3] = course_panel(role, distance, (i + 1) * env.unwrapped.step_dt, speed)
                if student:
                    # Match the rendered post-step state to the newest Student observation.
                    depth = info["observations"]["depth"][0, -(38 * 64):] * 3.0
                    frame[16:274, -356:-16, :3] = depth_tile(depth.detach().cpu().numpy())
                writer.append_data(frame)
                if course and status:
                    outcome = status
                    break
                if i % 50 == 0:
                    print(f"Step {i} vx={scene['robot'].data.root_lin_vel_b[0,0].item():.3f}", flush=True)
        if course:
            print(f"Course ended: {outcome}, last recorded x={distance:.2f} m", flush=True)
        if not path.is_file() or not path.stat().st_size:
            raise RuntimeError("No frames were recorded")
        if course:
            save_result(path, args, role, outcome, distance, furthest, frames * env.unwrapped.step_dt)
        print("Video saved", path.resolve(), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default=STUDENT_TASK, choices=[STUDENT_TASK])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--terrain", default="stairs", help="Single terrain name or course")
    parser.add_argument("--level", type=int, choices=range(9), default=5)
    parser.add_argument("--steps", type=int, help="Step limit (default: 1000 or automatic for course)")
    parser.add_argument("--vx", type=float, default=.5)
    parser.add_argument("--seed", type=int, default=42)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if not args.checkpoint.is_file() or (args.steps is not None and args.steps < 1):
        parser.error("Provide an existing model checkpoint and positive step count")
    args.enable_cameras = True
    launcher = AppLauncher(args)
    try:
        run(args, launcher.app)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        launcher.app.close()
