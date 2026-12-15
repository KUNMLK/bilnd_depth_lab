"""Exercise the comparison launcher without Isaac Sim or trained weights."""
import csv
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch
from contextlib import chdir


class CompareCourse(unittest.TestCase):
    def test_shared_settings_and_checkpoints(self):
        script = Path(__file__).resolve().parents[1] / "scripts/rsl_rl/compare_course.py"
        calls = []

        def simulate(cmd, check):
            self.assertTrue(check)
            self.assertIn("--headless", cmd)
            self.assertIn("--video", cmd)
            opts = {k: cmd[i + 1] for i, k in enumerate(cmd)
                    if k.startswith("--") and k not in ("--headless", "--video")}
            calls.append(opts)
            out = Path(opts["--course_dir"])
            role = opts["--task"].split("-")[-3]
            video = role + ".mp4"
            (out / video).touch()
            with (out / "course_results.csv").open("a", newline="") as stream:
                writer = csv.writer(stream)
                if stream.tell() == 0:
                    writer.writerow(["policy", "video", "max_x_m", "video_seconds", "status"])
                writer.writerow([role, video, 17., 34., "finish"])

        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            for role in ("blind", "teacher", "student"):
                folder = Path("logs/rsl_rl") / ("g1_" + role) / "test"
                folder.mkdir(parents=True)
                (folder / ("student_3000.pt" if role == "student" else "model_4999.pt")).touch()
            Path("selected.pt").touch()
            argv = [str(script), "--teacher", "selected.pt", "--seed", "17", "--level", "4",
                    "--vx", "0.6", "--steps", "2500"]
            with patch.object(sys, "argv", argv), patch("subprocess.run", simulate):
                runpy.run_path(str(script), run_name="__main__")
            self.assertEqual(len(calls), 3)
            self.assertEqual(calls[1]["--checkpoint"], str(Path("selected.pt").resolve()))
            self.assertIn("g1_blind", calls[0]["--checkpoint"])
            self.assertIn("g1_student", calls[2]["--checkpoint"])
            for call in calls:
                self.assertEqual(call["--terrain"], "course")
                self.assertEqual(call["--num_envs"], "1")
                for name in ("--level", "--vx", "--steps", "--seed"):
                    self.assertEqual(call[name], argv[argv.index(name) + 1])
                self.assertEqual(call["--course_dir"], calls[0]["--course_dir"])
