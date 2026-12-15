"""Place beside bilnd_depth_lab.sh and run python drive.py. Interactive simulation only."""
from contextlib import contextmanager
from datetime import datetime
import copy
import signal
import tempfile
import subprocess
import math
import os
from pathlib import Path
from queue import Empty, SimpleQueue
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "source/bilnd_depth_lab"))
ROLE, TERRAIN, LEVEL, SEED = "blind", "course", 5, 42
CHECKPOINT = ROOT.parent / "g1_rl_lab/logs/rsl_rl/g1_blind/2026-12-14_17-11-25-222146/model_4999.pt"
MUJOCO_DIR = Path(os.getenv("UNITREE_MUJOCO_DIR", ROOT.parent / "unitree_mujoco")).expanduser()


class Drive:
    def __init__(self):
        self.keys = SimpleQueue()
        self.auto = False
        self.reset()

    def reset(self):
        self.speed = 0  # tenths of m/s
        self.side = self.turn = 0
        self.paused = True
        self.end = None

    def key(self, code):
        if 32 <= code <= 126:
            self.keys.put(chr(code).upper())

    def poll(self):
        while True:
            try:
                k = self.keys.get_nowait()
            except Empty:
                return False
            if k == "T":
                self.auto = not self.auto
            elif k == "R":
                self.reset()
                return True
            elif self.end:
                continue
            elif k == "P":
                self.paused = not self.paused
            elif k in (" ", "X"):
                self.speed = self.side = self.turn = 0
            elif k in "WSADQE":
                self.paused = False
                if k in "WS":
                    self.speed = max(-10, min(10, self.speed + (1 if k == "W" else -1)))
                elif k in "AD":
                    self.side = 15 if k == "A" else -15
                else:
                    self.turn = 15 if k == "Q" else -15

    def command(self):
        return (self.speed / 10, .2 * sign(self.side), .3 * sign(self.turn))

    def advance(self):
        self.side -= sign(self.side)
        self.turn -= sign(self.turn)

    def panel(self):
        state = self.end or ("PAUSED" if self.paused else "RUN")
        vx, vy, yaw = self.command()
        return (f"{state}   Auto reset: {'ON' if self.auto else 'OFF'}\n"
                f"Target vx {vx:+.1f}   vy {vy:+.1f} m/s   yaw {yaw:+.1f} rad/s\n"
                "W/S speed   A/D side   Q/E turn   Space/X stop\n"
                "P pause   R reset   T auto reset")


@contextmanager
def terminal_controls(drive):
    """Read single keys from the foreground SSH terminal, retaining Ctrl+C."""
    import select
    import termios
    import tty

    fd = sys.stdin.fileno()
    original = termios.tcgetattr(fd)
    escape = 0

    def read_keys():
        nonlocal escape
        if not select.select([fd], [], [], 0)[0]:
            return
        data = os.read(fd, 256)
        if not data:
            raise EOFError("Control terminal disconnected")
        for code in data:
            # Ignore ANSI cursor/function keys including split ESC [ A/D sequences.
            if code == 27:
                escape = 1
            elif escape == 1:
                escape = 2 if code in (91, 79) else 0
            elif escape == 2:
                if 64 <= code <= 126:
                    escape = 0
            else:
                drive.key(code)

    try:
        tty.setcbreak(fd)
        print("Controls ready. Focus this terminal and press keys without Enter. "
              "Ctrl+C to exit.", flush=True)
        yield read_keys
    finally:
        # Drop pending movement keys and restore normal input before the save prompt.
        termios.tcsetattr(fd, termios.TCSAFLUSH, original)


def sign(x):
    return (x > 0) - (x < 0)


def restore(mj, sim, initial):
    # Keep the MjData object shared with the viewer and the ray caster.
    mj.mj_copyData(sim.d, sim.m, initial)
    sim.last.fill(0)
    sim.states.clear()
    sim.frames.clear()


class Recording:
    """Keep video temporary until the operator confirms at session exit."""
    def __init__(self, mj, model):
        self.mj, self.model = mj, model
        name = f"{ROLE}_{TERRAIN}_L{LEVEL}_{datetime.now():%Y%m%d_%H%M%S_%f}.mp4"
        self.path = ROOT / "logs" / "drive" / name
        self.tempdir = None
        self.ready = False
        self.encoder = self.renderer = None
        self.steps = 0
        self.stop = False
        self.enabled = os.getenv("DRIVE_VIDEO", "1") != "0"

    def request_stop(self, *_):
        self.stop = True

    def __enter__(self):
        self.old_handler = signal.signal(signal.SIGINT, self.request_stop)
        return self

    def capture(self, data, camera, terminal=False):
        if not self.enabled:
            return
        try:
            self._write(data, camera, terminal)
        except Exception as error:
            self.enabled = False
            print(f"Recording disabled: {error}. Keyboard control continues.", flush=True)
            self._finish()

    def _write(self, data, camera, terminal):
        self.steps += 1
        if self.steps % 2 == 0 and not terminal:
            return
        if self.encoder is None:
            from imageio_ffmpeg import get_ffmpeg_exe
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.renderer = self.mj.Renderer(self.model, height=720, width=1280)
            self.tempdir = tempfile.TemporaryDirectory(prefix=".recording-", dir=self.path.parent)
            self.pending = Path(self.tempdir.name) / "session.mp4"
            self.encoder = subprocess.Popen([
                get_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-n",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720",
                "-r", "25", "-i", "pipe:0", "-an", "-c:v", "libx264",
                "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                str(self.pending)], stdin=subprocess.PIPE, start_new_session=True)
            print("Recording temporarily. You can choose whether to save on exit.", flush=True)
        self.renderer.update_scene(data, camera=camera)
        self.encoder.stdin.write(self.renderer.render().tobytes())
        if terminal:
            self.steps = 0

    def _finish(self):
        try:
            if self.encoder is not None:
                with self.encoder:
                    self.encoder.stdin.close()
                if self.encoder.returncode or not self.pending.stat().st_size:
                    raise RuntimeError(f"Video encoding failed: {self.path}")
                self.ready = True
        except Exception as error:
            print(f"Video finalization failed: {error}", flush=True)
        finally:
            self.encoder = None
            if self.renderer is not None:
                try:
                    self.renderer.close()
                except Exception as error:
                    print(f"Renderer cleanup failed: {error}", flush=True)
                self.renderer = None

    @contextmanager
    def session(self):
        # Prompt only after both the recorder and the interactive viewer have closed.
        try:
            yield self
        finally:
            self.confirm_save()

    def confirm_save(self):
        try:
            if not self.ready:
                return
            try:
                answer = input("\nSave this simulation video? Type y or Y to save, or press Enter to discard [y/N]: ")
            except (EOFError, KeyboardInterrupt, OSError):
                answer = ""
            if answer.strip() in ("y", "Y"):
                self.pending.replace(self.path)
                print("Video saved:", self.path, flush=True)
            else:
                print("Video discarded.", flush=True)
        finally:
            if self.tempdir is not None:
                self.tempdir.cleanup()
                self.tempdir = None
            self.ready = False

    def __exit__(self, *exc):
        try:
            self._finish()
        finally:
            signal.signal(signal.SIGINT, self.old_handler)


def configure_viewer():
    # This entry point always opens a desktop viewer. Ignore inherited headless
    # settings before MuJoCo selects its context class at import time.
    if sys.platform.startswith("linux"):
        os.environ["MUJOCO_GL"] = os.getenv("DRIVE_GL", "glfw")
        if os.environ["MUJOCO_GL"] == "glfw":
            os.environ.pop("PYOPENGL_PLATFORM", None)
        print("Drive GL:", os.environ["MUJOCO_GL"], flush=True)


def main():
    if os.name != "posix" or not sys.stdin.isatty():
        raise SystemExit("Run python drive.py in an interactive Linux or macOS terminal (SSH: use ssh -t).")
    configure_viewer()
    import mujoco as mj
    import mujoco.viewer
    import numpy as np
    import torch
    from bilnd_depth_lab import course
    from bilnd_depth_lab.deployment import load_policy
    from bilnd_depth_lab.sim2sim import DT, Simulation, scene

    path = CHECKPOINT.expanduser().resolve(strict=True)
    torch.set_num_threads(1)
    actor, cfg = load_policy(ROLE, path)
    model = scene(MUJOCO_DIR, TERRAIN, LEVEL, SEED)
    sim = Simulation(model, cfg["joint_ids_map"], cfg, seed=SEED)
    d = sim.d
    initial = mj.MjData(model)
    mj.mj_copyData(initial, model, d)
    drive = Drive()
    print(path, drive.panel(), sep="\n", flush=True)
    with Recording(mj, model).session() as video, torch.inference_mode(), mujoco.viewer.launch_passive(
        model, d, show_left_ui=False, show_right_ui=False
    ) as viewer, video, terminal_controls(drive) as read_keys:
        with viewer.lock():
            viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 3.6, -30, -20
        previous = None
        while not video.stop and viewer.is_running():
            start = time.monotonic()
            read_keys()
            reset = drive.poll()
            if reset or (drive.end and drive.auto):
                with viewer.lock():
                    restore(mj, sim, initial)
                drive.reset()
            stepped = not drive.paused and not drive.end
            if stepped:
                obs = sim.observe(ROLE, np.asarray(drive.command()))
                action = actor(*(torch.as_tensor(x, dtype=torch.float32)[None] for x in obs))[0].numpy()
                sim.step(action)
                drive.advance()
                x, y, z = d.qpos[:3]
                if d.body("pelvis").xmat[8] < math.cos(.8) or z < .2:
                    drive.end = "Fall"
                elif TERRAIN == "course":
                    drive.end = course.result(x, y, z)
                if drive.end:
                    print(f"{drive.end} at x={x:.2f} m. R to reset.", flush=True)
            with viewer.lock():
                viewer.cam.lookat[:] = d.qpos[:3] + [.6, 0., -.15]
                if stepped:
                    camera = copy.copy(viewer.cam)
            if stepped:
                video.capture(d, camera, bool(drive.end))
            panel = drive.panel()
            if panel != previous:
                if hasattr(viewer, "set_texts"):
                    viewer.set_texts((mj.mjtFont.mjFONT_NORMAL, None, panel, ""))
                print(" | ".join(panel.splitlines()[:2]), flush=True)
                previous = panel
            viewer.sync()
            time.sleep(max(0., DT - (time.monotonic() - start)))


if __name__ == "__main__":
    main()
