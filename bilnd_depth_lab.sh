#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-}" in
    -i|install) python -m pip install --no-deps -e source/bilnd_depth_lab ;;
    list) python scripts/list_envs.py ;;
    asset) python -m bilnd_depth_lab.assets.robots.unitree ;;
    check) python -m bilnd_depth_lab.assets.robots.unitree
        for role in Blind Teacher Depth-Student; do
        python scripts/rsl_rl/check.py --headless --num_envs 8 --task "G1-${role}-Velocity-v0"
    done ;;
    -t|train) shift; exec python scripts/rsl_rl/train.py "$@" ;;
    export) shift; exec python scripts/rsl_rl/export.py "$@" ;;
    sim2sim) shift; exec python scripts/rsl_rl/sim2sim.py "$@" ;;
    -p|play) shift; exec python scripts/rsl_rl/play.py "$@" ;;
    *) echo "Usage: bash bilnd_depth_lab.sh {install|list|asset|check|train|play|export|sim2sim} [options]"; exit 2 ;;
esac
