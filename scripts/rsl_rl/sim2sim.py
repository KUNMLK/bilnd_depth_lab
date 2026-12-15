"""Replay a trained G1 checkpoint in Unitree's MuJoCo scene."""
import argparse
from contextlib import ExitStack
from datetime import datetime
import math
import os
from pathlib import Path
import time

from compare_course import checkpoint, TASKS
from play_depth import course_panel, depth_tile, save_result


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--role", choices=TASKS, required=True)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--mujoco_dir", type=Path, default=os.getenv("UNITREE_MUJOCO_DIR", "../unitree_mujoco"))
    p.add_argument("--terrain", choices=("flat", "course"), default="flat")
    p.add_argument("--level", type=int, choices=range(9), default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--vx", type=float, default=.5)
    p.add_argument("--vy", type=float, default=0.)
    p.add_argument("--yaw", type=float, default=0., help="Yaw rate in rad/s")
    p.add_argument("--steps", type=int)
    p.add_argument("--headless", action="store_true")
    p.add_argument("--video", action="store_true")
    p.add_argument("--output", type=Path, default=Path("logs/sim2sim"))
    a = p.parse_args()
    if not all(map(math.isfinite, (a.vx, a.vy, a.yaw))) or a.seed < 0:
        p.error("Expected finite commands and a nonnegative seed")
    if a.terrain == "course" and a.vx <= 0:
        p.error("Use positive --vx on the course")
    if a.steps is None:
        a.steps = math.ceil((17 / a.vx + 10) * 50) if a.terrain == "course" else 1000
    if a.steps < 1:
        p.error("--steps must be positive")
    try:
        a.checkpoint = checkpoint(a.role, a.checkpoint)
    except OSError as exc:
        p.error(f"Pass --checkpoint with a trained {a.role} file. {exc}")
    if not (a.mujoco_dir.expanduser() / "unitree_robots/g1/scene_29dof.xml").is_file():
        p.error("Set UNITREE_MUJOCO_DIR to your unitree_mujoco checkout")
    return a


def run(args):
    if args.headless and args.video:
        os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco as mj
    import numpy as np
    import torch
    from bilnd_depth_lab import course
    from bilnd_depth_lab.sim2sim import DT, Simulation, scene
    from bilnd_depth_lab.deployment import load_policy

    torch.set_num_threads(1)
    actor, config = load_policy(args.role, args.checkpoint)
    model = scene(args.mujoco_dir, args.terrain, args.level, args.seed)
    sim = Simulation(model, config["joint_ids_map"], config)
    d = sim.d
    cmd = np.array([args.vx, args.vy, args.yaw])
    track = args.terrain == "course"
    label = args.role.title()
    print(f"{label} | {args.checkpoint} | {args.terrain} | 50 Hz", flush=True)
    best, status = 0., "step limit"
    with ExitStack() as stack, torch.inference_mode():
        viewer = None
        if not args.headless:
            from mujoco.viewer import launch_passive
            viewer = stack.enter_context(launch_passive(model, d))
        camera = mj.MjvCamera()
        mj.mjv_defaultCamera(camera)
        camera.distance, camera.azimuth, camera.elevation = 3.6, -30, -20
        if args.video:
            import imageio.v2 as imageio
            args.output.mkdir(parents=True, exist_ok=True)
            path = args.output / f"{label}_{args.terrain}_L{args.level}_{datetime.now():%Y%m%d_%H%M%S_%f}.mp4"
            renderer = stack.enter_context(mj.Renderer(model, height=720, width=1280))
            writer = stack.enter_context(imageio.get_writer(str(path), fps=50, codec="libx264", quality=8))
        for _ in range(args.steps):
            start = time.monotonic()
            if viewer and not viewer.is_running():
                status = "closed"
                break
            observations = sim.observe(args.role, cmd)
            inputs = [torch.as_tensor(x, dtype=torch.float32)[None] for x in observations]
            action = actor(*inputs)[0].numpy()
            if args.video:
                camera.lookat[:] = d.qpos[:3] + [.6, 0, -.15]
                renderer.update_scene(d, camera=camera)
                frame = renderer.render()
                if track:
                    frame[16:88, 16:320] = course_panel(label, d.qpos[0], d.time, d.qvel[0])
                if args.role == "student":
                    frame[16:274, -356:-16] = depth_tile(sim.frames[-1] * 3)
                writer.append_data(frame)
            sim.step(action)
            x, y, z = d.qpos[:3]
            best = max(best, x)
            if viewer:
                with viewer.lock():
                    viewer.cam.lookat[:] = [x + .6, y, z - .15]
                    if d.time < .03:
                        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 3.6, -30, -20
                viewer.sync()
                time.sleep(max(0., DT - (time.monotonic() - start)))
            outcome = course.result(x, y, z) if track else None
            if d.body("pelvis").xmat[8] < math.cos(.8) or z < .2:
                status = "fall"
                break
            if outcome:
                status = outcome
                break
    print(f"{label}: {status} | x={d.qpos[0]:.3f} m | max={best:.3f} m | t={d.time:.2f} s")
    if args.video:
        print("Video saved", path.resolve())
        if track:
            save_result(path, args, label, status, d.qpos[0], best, d.time)


if __name__ == "__main__":
    run(parse_args())
