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
    p.add_argument("--show_heightmap", action="store_true", help="Draw terrain samples in 3D")
    p.add_argument("--show_rays", action="store_true", help="Draw selected Student camera rays")
    p.add_argument("--save_sensors", action="store_true", help="Save compressed sensor samples")
    p.add_argument("--sensor_stride", type=int, default=10, help="Policy steps between saved samples")
    p.add_argument("--depth_gaussian", type=float, default=0., help="Noise standard deviation in metres")
    p.add_argument("--depth_uniform", type=float, default=0., help="Uniform noise half-width in metres")
    p.add_argument("--depth_dropout", type=float, default=0., help="Probability of losing each valid pixel")
    a = p.parse_args()
    if a.sensor_stride < 1:
        p.error("--sensor_stride must be positive")
    if a.headless and not a.video and (a.show_heightmap or a.show_rays):
        p.error("Use --video to draw sensor overlays in headless mode")
    if a.role != "student" and (a.show_rays or a.depth_gaussian or a.depth_uniform or a.depth_dropout):
        p.error("Camera rays and depth noise require --role student")
    if a.role == "blind" and (a.save_sensors or a.show_heightmap):
        p.error("Blind has no terrain or camera sensors")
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
    from bilnd_depth_lab.raycaster import DepthNoise
    noise = DepthNoise(args.depth_gaussian, args.depth_uniform, args.depth_dropout)
    sim = Simulation(model, config["joint_ids_map"], config, noise=noise, seed=args.seed)
    d = sim.d
    cmd = np.array([args.vx, args.vy, args.yaw])
    track = args.terrain == "course"
    label = args.role.title()
    print(f"{label} | {args.checkpoint} | {args.terrain} | 50 Hz", flush=True)
    name = f"{label}_{args.terrain}_L{args.level}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    if args.save_sensors:
        import json
        folder = args.output / name
        folder.mkdir(parents=True)
        (folder / "args.json").write_text(json.dumps(vars(args), indent=2, default=str))
        print("Sensor frames", folder.resolve(), flush=True)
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
            path = args.output / f"{name}.mp4"
            renderer = stack.enter_context(mj.Renderer(model, height=720, width=1280))
            writer = stack.enter_context(imageio.get_writer(str(path), fps=50, codec="libx264", quality=8))
        for step in range(args.steps):
            start = time.monotonic()
            if viewer and not viewer.is_running():
                status = "closed"
                break
            observations = sim.observe(args.role, cmd)
            if args.role == "student" and args.show_heightmap:
                sim.rays.scan()  # Diagnostic only. Never part of the Student observation.
            if args.save_sensors and step % args.sensor_stride == 0:
                sim.rays.save(folder / f"{step:06d}.npz")
            inputs = [torch.as_tensor(x, dtype=torch.float32)[None] for x in observations]
            action = actor(*inputs)[0].numpy()
            if args.video:
                camera.lookat[:] = d.qpos[:3] + [.6, 0, -.15]
                renderer.update_scene(d, camera=camera)
                sim.rays.draw(renderer.scene, args.show_heightmap, args.show_rays)
                frame = renderer.render()
                if track:
                    frame[16:88, 16:320] = course_panel(label, d.qpos[0], d.time, d.qvel[0])
                if args.role == "student":
                    frame[16:274, -356:-16] = depth_tile(sim.frames[-1] * 3)
                writer.append_data(frame)
            if viewer:
                x, y, z = d.qpos[:3]
                with viewer.lock():
                    if args.show_heightmap or args.show_rays:
                        viewer.user_scn.ngeom = 0
                        sim.rays.draw(viewer.user_scn, args.show_heightmap, args.show_rays)
                    viewer.cam.lookat[:] = [x + .6, y, z - .15]
                    if step == 0:
                        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 3.6, -30, -20
                viewer.sync()
            sim.step(action)
            x, y, z = d.qpos[:3]
            if viewer:
                time.sleep(max(0., DT - (time.monotonic() - start)))
            best = max(best, x)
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
