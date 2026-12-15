"""Launch four separate Kit processes and resume only this run's own PPO checkpoints."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="G1-Blind-Velocity-v0",
                        choices=["G1-Blind-Velocity-v0", "G1-Teacher-Velocity-v0"])
    parser.add_argument("--num_envs", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--iterations", nargs=4, type=int, default=[1500, 1000, 1000, 1500])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--no_mirror", action="store_true", help="Disable PPO augmentation and mirror loss")
    args = parser.parse_args()
    if min(args.iterations) < 1 or args.num_envs < 1:
        parser.error("Positive environment count and stage lengths required")
    train = Path(__file__).resolve().with_name("train.py")
    previous = None
    with tempfile.TemporaryDirectory() as tmp:
        for terrain, count in zip(("flat", "rough", "stair_mix", "mixed"), args.iterations):
            output = Path(tmp) / terrain
            cmd = [sys.executable, str(train), "--task", args.task, "--headless",
                   "--num_envs", str(args.num_envs), "--seed", str(args.seed),
                   "--device", args.device, "--terrain", terrain, "--max_iterations",
                   str(count), "--checkpoint_out", str(output)]
            if args.no_mirror:
                cmd.append("--no_mirror")
            if previous:
                cmd.extend(["--resume", str(previous)])
            print("Starting", terrain, count, flush=True)
            subprocess.run(cmd, check=True)
            previous = Path(output.read_text().strip())
            if not previous.is_file():
                raise FileNotFoundError(previous)
            print("Finished", terrain, previous, flush=True)


if __name__ == "__main__":
    main()
