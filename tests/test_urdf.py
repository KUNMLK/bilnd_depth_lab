import ast
from pathlib import Path
import tempfile
import unittest
from bilnd_depth_lab.assets.robots.unitree import urdf_path, validate_urdf, RELATIVE_MODEL


class AssetChecks(unittest.TestCase):
    def test_nested_checkout(self):
        with tempfile.TemporaryDirectory() as tmp:
            nested = Path(tmp) / "unitree_ros" / RELATIVE_MODEL
            nested.parent.mkdir(parents=True)
            nested.touch()
            self.assertEqual(urdf_path(tmp), nested)
            self.assertEqual(urdf_path(Path(tmp) / "unitree_ros"), nested)

    def test_missing_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                validate_urdf(urdf_path(tmp))

    @unittest.skipUnless(urdf_path().is_file(), "Set UNITREE_ROS_DIR for real asset checks")
    def test_official_model(self):
        source = Path(__file__).resolve().parents[1] / "source/bilnd_depth_lab/bilnd_depth_lab/robot.py"
        tree = ast.parse(source.read_text())
        names = next(ast.literal_eval(k.value) for k in ast.walk(tree)
                     if isinstance(k, ast.keyword) and k.arg == "joint_sdk_names")
        self.assertEqual(len(validate_urdf(urdf_path(), names)), 29)
