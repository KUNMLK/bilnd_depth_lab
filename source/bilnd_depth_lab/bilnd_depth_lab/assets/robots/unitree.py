"""Local Unitree ROS asset paths. Can be checked without starting Isaac Sim."""
import os
from pathlib import Path
import xml.etree.ElementTree as ET

UNITREE_ROS_DIR = os.environ.get("UNITREE_ROS_DIR", "/root/gpufree-data/unitree_ros")
RELATIVE_MODEL = Path("robots/g1_description/g1_29dof_rev_1_0.urdf")


def urdf_path(directory=None):
    root = Path(UNITREE_ROS_DIR if directory is None else directory).expanduser().resolve()
    direct = root / RELATIVE_MODEL
    nested = root / "unitree_ros" / RELATIVE_MODEL
    if not direct.is_file() and nested.is_file():
        return nested
    return direct


def validate_urdf(path, expected_names=None):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Set UNITREE_ROS_DIR to the repository containing robots/g1_description.")
    root = ET.parse(path).getroot()
    joints = [j.attrib["name"] for j in root.findall("joint") if j.get("type") != "fixed"]
    if len(joints) != 29 or len(set(joints)) != 29:
        raise ValueError(f"Expected 29 unique movable joints, found {len(joints)} in {path}")
    if expected_names is not None and set(joints) != set(expected_names):
        raise ValueError(f"G1 joint mismatch: {set(joints) ^ set(expected_names)}")
    required = {"pelvis", "torso_link", "left_ankle_roll_link", "right_ankle_roll_link"}
    missing = required - {link.attrib["name"] for link in root.findall("link")}
    if missing:
        raise ValueError(f"Missing G1 links: {missing}")
    meshes = {path.parent / m.attrib["filename"] for m in root.iter("mesh")}
    if not meshes:
        raise ValueError("Expected G1 visual meshes")
    for mesh in sorted(meshes):
        if not mesh.is_file() or mesh.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty mesh: {mesh}. Keep the full meshes directory.")
        with mesh.open("rb") as f:
            if f.read(64).startswith(b"version https://git-lfs.github.com/spec/"):
                raise ValueError(f"Mesh is a Git LFS pointer: {mesh}")
    print(f"G1 URDF OK: {path} ({len(joints)} movable joints, {len(meshes)} mesh files)")
    return joints


if __name__ == "__main__":
    validate_urdf(urdf_path())
