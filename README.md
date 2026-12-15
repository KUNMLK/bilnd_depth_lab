# G1 RL Lab

[![Isaac Sim](https://img.shields.io/badge/Isaac_Sim-5.0-silver)](https://docs.isaacsim.omniverse.nvidia.com/5.0.0/index.html)
[![Isaac Lab](https://img.shields.io/badge/Isaac_Lab-2.2.1-silver)](https://github.com/isaac-sim/IsaacLab/tree/v2.2.1)
[![RSL-RL](https://img.shields.io/badge/RSL--RL-2.3.3-silver)](https://github.com/leggedrobotics/rsl_rl/tree/v2.3.3)
[![License](https://img.shields.io/badge/License-Apache_2.0-yellow)](LICENSE)

## Overview

This repository contains three velocity-tracking tasks for the **Unitree G1 (29 DoF)** in [Isaac Lab](https://github.com/isaac-sim/IsaacLab). All three policies run at 50 Hz and output joint position targets.

| Task | Actor observations | Training |
| --- | --- | --- |
| `G1-Blind-Velocity-v0` | Five steps of proprioception, velocity commands and previous actions | PPO |
| `G1-Teacher-Velocity-v0` | Current robot state, commands, previous action, base linear velocity and a 17 × 11 terrain height scan | PPO |
| `G1-Depth-Student-Velocity-v0` | Blind policy inputs and three 64 × 38 depth frames | Online distillation |

Blind and Teacher use RSL-RL symmetry augmentation and mirror loss (coefficient 0.1). Each PPO minibatch includes the original samples followed by their reflections. The height scan is reflected across the robot’s sagittal plane for both critics and the Teacher actor. Check `Loss/symmetry` in TensorBoard. Pass `--no_mirror` to `train.py` or `train_staged.py` to disable both features. The Student uses mirrored depth, proprioception and target actions during distillation, with no additional mirror loss. Pass `--no_mirror` to disable Student augmentation.

The Blind and Teacher policies train independently. Both critics receive the height scan and base linear velocity. To train the Depth Student, start with a trained Teacher checkpoint.

## Installation

Use Linux, Python 3.11 and [Isaac Lab v2.2.1](https://github.com/isaac-sim/IsaacLab/tree/v2.2.1) with Isaac Sim 5.0. Activate your Isaac Lab environment and clone both repositories outside the Isaac Lab source tree.

```bash
conda activate isaaclab
git clone https://github.com/KUNMLK/bilnd_depth_lab.git
git clone https://github.com/unitreerobotics/unitree_ros.git
cd bilnd_depth_lab
export UNITREE_ROS_DIR="$(cd ../unitree_ros && pwd)"

python -m pip install "rsl-rl-lib==2.3.3" tensorboard trimesh -r requirements-deploy.txt
bash bilnd_depth_lab.sh install
```

If you already have [unitree_ros](https://github.com/unitreerobotics/unitree_ros), set `UNITREE_ROS_DIR` to the directory containing `robots/` in each new shell. Isaac Sim imports `robots/g1_description/g1_29dof_rev_1_0.urdf` directly. Keep the mesh files in their original locations.

```bash
bash bilnd_depth_lab.sh list     # List registered tasks
bash bilnd_depth_lab.sh asset    # Check the URDF, joints and meshes
bash bilnd_depth_lab.sh check    # Run 10 simulation steps per task
```

## Training

### Blind and Teacher

Run either command from the repository root. Each stage starts a new simulation and loads the previous stage's policy and optimizer.

```bash
python scripts/rsl_rl/train_staged.py --task G1-Blind-Velocity-v0 --num_envs 4096 --seed 42
python scripts/rsl_rl/train_staged.py --task G1-Teacher-Velocity-v0 --num_envs 4096 --seed 42
```

| Stage | Terrain | Iterations | Final checkpoint |
| --- | --- | ---: | --- |
| `flat` | Flat ground | 1,500 | `model_1499.pt` |
| `rough` | Adds boxes and slopes | 1,000 | `model_2499.pt` |
| `stair_mix` | Adds ascending and descending stairs | 1,000 | `model_3499.pt` |
| `mixed` | Adds gaps, stepping stones and stairs with varying step heights | 1,500 | `model_4999.pt` |

Use `--iterations 1500 1000 1000 1500` to set the four stage lengths. Stages advance on iteration count. Within each stage, the terrain difficulty changes with the distance each robot travels.

To train on all nine terrains from the start, run a single PPO job with `train.py`. For a single terrain, replace `mixed` with a terrain name such as `stairs`.

```bash
python scripts/rsl_rl/train.py --task G1-Blind-Velocity-v0 \
    --terrain mixed --num_envs 4096 --max_iterations 5000 --seed 42 --headless
```

Each run writes to a separate directory under `logs/rsl_rl/g1_blind/`, `logs/rsl_rl/g1_teacher/` or `logs/rsl_rl/g1_student/`. To resume a run, pass `--resume <checkpoint>` to `train.py`. The value of `--max_iterations` specifies how many additional iterations to run.

```bash
tensorboard --logdir logs/rsl_rl
```

### Depth Student

Set `TEACHER` to the checkpoint from the Teacher run you want to distill. Replace `<run>` in the examples with the corresponding run directory.

```bash
TEACHER="logs/rsl_rl/g1_teacher/<run>/model_4999.pt"

python scripts/rsl_rl/train.py --task G1-Depth-Student-Velocity-v0 \
    --teacher_checkpoint "$TEACHER" --num_envs 128 \
    --max_iterations 3000 --mix_steps 500 --seed 42 --headless
```

The Teacher stays frozen and supplies target actions throughout training. Over the first 500 iterations, the probability of executing a Teacher action decreases linearly from 1 to 0. The Student then controls every environment. When resuming, use the same Teacher checkpoint and `--mix_steps` value.

## Playback

Use the task ID that matches the checkpoint. For example, run the Teacher on stairs at a commanded forward speed of 0.5 m/s.

```bash
python scripts/rsl_rl/play.py --task G1-Teacher-Velocity-v0 \
    --checkpoint "$TEACHER" --num_envs 1 --terrain stairs --level 5 --vx 0.5
```

- `--terrain` accepts `flat`, `boxes`, `slope`, `downslope`, `stairs`, `downstairs`, `gaps`, `stepping_stones` and `random_stairs`, as well as the terrain groups above.
- `--level` selects a difficulty band from 0 to 8 for playback or environment checks. Flat ground is the same at every level.
- `--vx` fixes the forward speed command in m/s and sets the lateral and yaw commands to zero. Omit it to sample velocity commands.

### Video recording

Install the recording dependencies and add `--video --headless` to a `play.py` command to save a third-person MP4 next to the checkpoint.

```bash
python -m pip install imageio imageio-ffmpeg matplotlib pillow
```

For the Depth Student, [play_depth.py](scripts/rsl_rl/play_depth.py) records the latest depth frame from the policy input in the upper-right corner. It runs one environment and saves the video automatically.

```bash
STUDENT="logs/rsl_rl/g1_student/<run>/student_3000.pt"

python scripts/rsl_rl/play_depth.py --checkpoint "$STUDENT" \
    --terrain stairs --level 5 --vx 0.5 --steps 1000 --headless
```

### Continuous course

Record Blind, Teacher and Depth Student on the same 17 m course. Run the comparison from the repository root. It launches one headless simulation at a time and saves three MP4s and `course_results.csv` under `logs/course_compare/<run>/`.

```bash
python scripts/rsl_rl/compare_course.py --level 2 --vx 0.5 --seed 42
```

The default checkpoint for each role is the most recently modified `model_4999.pt` (Blind and Teacher) or `student_3000.pt` (Student) in its own training logs. If no matching file exists, the script checks `checkpoints/<role>/<role>_final.pt`. Check the printed paths or select all three explicitly.

```bash
python scripts/rsl_rl/compare_course.py --level 2 --vx 0.5 --seed 42 \
    --blind checkpoints/blind/blind_final.pt \
    --teacher checkpoints/teacher/teacher_final.pt \
    --student checkpoints/student/student_final.pt
```

To record just one policy, use `play.py --terrain course` with its task ID and checkpoint. The original Student command also works. Individual runs save the MP4 and CSV beside the checkpoint.

```bash
python scripts/rsl_rl/play.py --task G1-Teacher-Velocity-v0 --checkpoint "$TEACHER" \
    --terrain course --level 2 --vx 0.5 --seed 42 --headless
```

Course playback disables mass and material randomization, initial joint velocity noise and external pushes for all three policies. The same camera follows each robot. The robot starts on the flat and walks along +X over ascending stairs, a landing, descending stairs, two gaps, five rows of stepping stones and a final flight of uneven steps up and down.

```bash
python scripts/rsl_rl/play_depth.py --checkpoint "$STUDENT" \
    --terrain course --level 2 --vx 0.5 --seed 42 --headless
```

The upper-left panel shows the policy, section, forward displacement, elapsed simulation time and measured forward speed. Only the Student video includes a depth inset. The CSV reports the last recorded position, maximum forward displacement, video duration, outcome and checkpoint for each run.

Choose a difficulty from 0 to 8. A fixed level and seed reproduce the same terrain. The step budget adapts to the commanded speed unless you set `--steps` explicitly. At 0.5 m/s, allow at least 34 seconds for the nominal crossing. The default course budget at this speed is about 59 seconds.

Recording stops at the finish line, on episode termination, on leaving the course, on dropping below the track height threshold or at the step limit. The terminal reports the reason and the last recorded position. Reaching the finish measures base displacement only. The script does not count individual foot contacts or splice retries together.

## Policy export

Training saves the nominal Isaac Lab configuration in `deployment.json` beside the
checkpoints. At the end of each PPO stage or Student run, the final checkpoint
is exported to `deploy/<checkpoint stem>/` inside that run. The original
`.pt` files remain available for playback and resuming training.

- `exported/policy.onnx` returns 29 raw actions. The Student graph includes its
  trained proprioception normalizer and depth encoder.
- `params/deploy.yaml` stores the joint map, control period, PD gains, torque
  limits, action offsets and scales, observation history and model checksum.
  Gains and torque limits follow SDK order. Joint targets follow policy order.

The layout follows [Unitree RL Lab](https://github.com/unitreerobotics/unitree_rl_lab/blob/main/source/unitree_rl_lab/unitree_rl_lab/utils/export_deploy_cfg.py).
This project's MuJoCo runner handles the extra terrain and depth inputs.
The stock Unitree C++ controller would need corresponding sensor adapters.

To export existing checkpoints, set `BLIND`, `TEACHER` and `STUDENT` to trusted
checkpoint paths and run the commands below. Each explicit output directory
holds one policy. Reusing it replaces the previous export.

```bash
python -m pip install -r requirements-deploy.txt
bash bilnd_depth_lab.sh export --role blind --checkpoint "$BLIND" --output deploy/blind
bash bilnd_depth_lab.sh export --role teacher --checkpoint "$TEACHER" --output deploy/teacher
bash bilnd_depth_lab.sh export --role student --checkpoint "$STUDENT" --output deploy/student
```

The exporter checks the ONNX graph and compares four batches against PyTorch
on CPU before writing either file. If automatic export fails, resolve the
reported error and rerun the export command using the saved checkpoint.
For legacy runs without `deployment.json`, the runner uses project defaults.
Keep `joint_names.json` with old PPO checkpoints when available.

| Role | ONNX inputs, float32 | Output |
| --- | --- | --- |
| Blind | `obs [1,480]` | `actions [1,29]` |
| Teacher | `obs [1,286]` | `actions [1,29]` |
| Student | `obs [1,480]`, `depth [1,7296]` | `actions [1,29]` |

## Isaac Lab to MuJoCo

Replay PyTorch checkpoints or ONNX exports with the G1 model from
[unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco/tree/main/unitree_robots/g1).
The Python runner uses the [Unitree RL Lab G1 joint map](https://github.com/unitreerobotics/unitree_rl_lab/blob/main/deploy/robots/g1_29dof/config/policy/velocity/v0/params/deploy.yaml)
and this project's neutral pose, gains, torque limits and action scale.
It runs the policy and simulation in one process. Isaac Sim, the C++ simulator,
DDS, a gamepad and ONNX export are unnecessary.

From the project root with Python 3.11 and PyTorch installed, run:

```bash
git clone https://github.com/unitreerobotics/unitree_mujoco.git ../unitree_mujoco
export UNITREE_MUJOCO_DIR="$(cd ../unitree_mujoco && pwd)"
python -m pip install -r requirements-sim2sim.txt
bash bilnd_depth_lab.sh install
```

If you already have the simulator, set `UNITREE_MUJOCO_DIR` to its repository root.
Start on flat ground in the desktop viewer. Pass a trusted local checkpoint.

```bash
bash bilnd_depth_lab.sh sim2sim --role blind --checkpoint "$BLIND" --vx 0.5
bash bilnd_depth_lab.sh sim2sim --role teacher --checkpoint "$TEACHER" --vx 0.5
bash bilnd_depth_lab.sh sim2sim --role student --checkpoint "$STUDENT" --vx 0.5
```

To run an exported policy, pass its ONNX path. Keep the sibling
`exported/` and `params/` directories together. The loader checks the role,
joint order, tensor shapes and SHA-256 digest before starting MuJoCo.

```bash
bash bilnd_depth_lab.sh sim2sim --role student --checkpoint deploy/student/exported/policy.onnx \
    --terrain course --level 5 --vx 0.5 --headless --video
```

To record all three runs on the same 17 m course on a Linux GPU server:

```bash
for role in blind teacher student; do
    bash bilnd_depth_lab.sh sim2sim --role "$role" --terrain course \
        --level 5 --seed 42 --vx 0.5 --headless --video
done
```

Without `--checkpoint`, the runner uses the same final checkpoint lookup as
`compare_course.py`. Check the path printed at startup, especially if you have
multiple training runs. Use `--output` to change the default `logs/sim2sim/`
directory. Course recordings append a row to `course_results.csv`. Only Student
videos show the most recent depth input. Headless video defaults to EGL.
Omit `--video` for headless evaluation without a renderer.

The policy runs at 50 Hz with ten 2 ms torque updates per action. Commands
are `--vx`, `--vy` in m/s and `--yaw` in rad/s. Use `--steps` to limit policy
updates. The viewer follows the pelvis. Each invocation ends after one attempt.
Contact dynamics and termination checks can differ from Isaac Lab.

- Blind uses five samples per observation term (480 values).
- Teacher uses 286 values including a yaw-aligned 17 × 11 terrain scan.
- Student uses the Blind observation and three 64 × 38 depth images. Rays hit
  terrain only. Optical-axis distances are clipped at 3 m and divided by 3.

Keep `joint_names.json` beside new PPO checkpoints. Older PPO runs default
to the official G1 joint map. If your Isaac import uses another order, supply
a JSON array of all 29 joint names in policy order beside the checkpoint.
Student checkpoints carry their own joint names.

Run the integration checks with `python -m unittest discover -s tests -p test_sim2sim.py`
after setting `UNITREE_MUJOCO_DIR`.

### MuJoCo sensor inspection

The Python ray caster uses MuJoCo geometry group 2 for terrain. Its hit-point
outputs and pixel loss model follow [mujoco_ray_caster](https://github.com/Albusgive/mujoco_ray_caster).
No plugin build is required. All extra displays and noise are disabled by default.

```bash
bash bilnd_depth_lab.sh sim2sim --role teacher --checkpoint deploy/teacher/exported/policy.onnx \
    --terrain course --level 5 --headless --video --show_heightmap

bash bilnd_depth_lab.sh sim2sim --role student --checkpoint deploy/student/exported/policy.onnx \
    --terrain course --level 5 --headless --video --show_rays --save_sensors --sensor_stride 10
```

- `--show_heightmap` draws 187 terrain samples in the viewer or video. Green
  marks nominal ground height, red higher surfaces and blue lower ones.
  On Student this runs an extra diagnostic scan outside the actor inputs.
- `--show_rays` draws a subset of Student camera rays to clean terrain hits.
  The video inset always shows the newest depth image used by Student.
- `--depth_gaussian 0.02` adds Gaussian noise with a 2 cm standard deviation.
  `--depth_uniform 0.01` adds uniform noise between -1 and +1 cm.
  `--depth_dropout 0.1` zeros 10% of valid pixels on average. These options
  affect Student inference, including the three-frame history. Noise uses an
  independent generator initialized with `--seed`. Misses stay at 3 m.
- Blind runs without either sensor. Drawing adds no collision geometry.

`--save_sensors` writes `args.json` and compressed NumPy frames under
`logs/sim2sim/<run>/` even without video. Frame numbers are zero-based policy
steps. The default stride of 10 records at 5 Hz. Use 1 for every step.
Each frame contains pre-action `time_s`, `qpos` and the sampled sensor fields:

| Fields | Layout and units |
| --- | --- |
| `scan_profile`, `scan_valid` | 11 × 17, clipped pelvis height minus terrain height minus 0.78 m, and hit mask |
| `camera_clean`, `camera_depth` | 38 × 64 optical-axis depth in metres before and after noise. Divide by 3 for the Student input |
| `camera_valid`, `camera_lost` | Geometric hit mask and simulated dropout mask |
| `scan_pos_w`, `camera_pos_w` | Clean XYZ hits in world coordinates, metres. Invalid entries are NaN |
| `scan_pos_b`, `camera_pos_b` | Clean XYZ hits relative to the yaw-aligned torso or optical centre, x forward, y left, z up |

## Acknowledgements

The G1 configuration and locomotion tasks are adapted from [Unitree RL Lab](https://github.com/unitreerobotics/unitree_rl_lab). The simulation uses [Isaac Lab](https://github.com/isaac-sim/IsaacLab) and PPO training uses [RSL-RL](https://github.com/leggedrobotics/rsl_rl). See [NOTICE](NOTICE) for source revisions and attribution.
