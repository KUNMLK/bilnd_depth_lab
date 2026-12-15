"""Export a trusted G1 checkpoint to ONNX and deploy.yaml on CPU."""
import argparse
from pathlib import Path

from compare_course import TASKS, checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", required=True, choices=TASKS)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, help="Bundle directory (default: deploy/<checkpoint stem> under run)")
    args = parser.parse_args()
    from bilnd_depth_lab.deployment import export_bundle
    export_bundle(args.role, checkpoint(args.role, args.checkpoint), args.output)


if __name__ == "__main__":
    main()
