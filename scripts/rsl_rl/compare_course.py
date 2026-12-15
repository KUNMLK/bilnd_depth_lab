"""Run three independent Isaac Sim processes on the same course, one at a time."""
import argparse
import csv
from datetime import datetime
import math
from pathlib import Path
import subprocess
import sys

TASKS = {
    "blind": ("G1-Blind-Velocity-v0", "model_4999.pt"),
    "teacher": ("G1-Teacher-Velocity-v0", "model_4999.pt"),
    "student": ("G1-Depth-Student-Velocity-v0", "student_3000.pt"),
}


def checkpoint(role, explicit):
    if explicit is not None:
        return explicit.expanduser().resolve(strict=True)
    runs = Path("logs/rsl_rl") / f"g1_{role}"
    candidates = [p for p in runs.glob("*/" + TASKS[role][1]) if p.is_file()]
    if candidates:
        return max(candidates, key=lambda p: p.stat().st_mtime_ns).resolve()
    return (Path("checkpoints") / role / f"{role}_final.pt").resolve(strict=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for role in TASKS:
        parser.add_argument("--" + role, type=Path, help=f"Explicit {role} checkpoint")
    parser.add_argument("--level", type=int, choices=range(9), default=2)
    parser.add_argument("--vx", type=float, default=.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, help="Optional step limit for each attempt")
    args = parser.parse_args()
    if not math.isfinite(args.vx) or args.vx <= 0 or (args.steps is not None and args.steps < 1):
        parser.error("Use positive --vx and --steps")
    paths = {}
    for role in TASKS:
        try:
            path = checkpoint(role, getattr(args, role))
        except OSError as exc:
            parser.error(f"Pass --{role} with a checkpoint path. {exc}")
        if not path.is_file():
            parser.error(f"Expected a file for --{role}: {path}")
        paths[role] = path
        print(f"{role}: {path}", flush=True)
    out = Path("logs/course_compare") / f"L{args.level}_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(parents=True)
    print("Output:", out.resolve(), flush=True)
    for role, (task, _) in TASKS.items():
        cmd = [sys.executable, str(Path(__file__).with_name("play.py")), "--task", task,
               "--checkpoint", str(paths[role]), "--terrain", "course", "--num_envs", "1",
               "--level", str(args.level), "--vx", str(args.vx), "--seed", str(args.seed),
               "--device", args.device, "--course_dir", str(out), "--headless", "--video"]
        if args.steps is not None:
            cmd.extend(["--steps", str(args.steps)])
        subprocess.run(cmd, check=True)
        summary = out / "course_results.csv"
        if not summary.is_file():
            raise RuntimeError(f"{role} did not produce a result")
        with summary.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        if not rows or rows[-1]["policy"].lower() != role or not (out / rows[-1]["video"]).is_file():
            raise RuntimeError(f"{role} did not finish recording")
    for row in rows:
        print(f"{row['policy']:8} {row['status']:20} {row['max_x_m']} m   {row['video_seconds']} s")
    print("Results:", summary.resolve())


if __name__ == "__main__":
    main()
