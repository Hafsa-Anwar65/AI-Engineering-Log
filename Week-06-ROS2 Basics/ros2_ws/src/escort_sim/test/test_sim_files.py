"""Fast checks that need no Gazebo: maths helpers, the world layout and the robot model."""
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from escort_sim.explore import angle_diff, yaw_from_quaternion

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG / "worlds"))
from make_world import FURNITURE, WALLS, make_world  # noqa: E402

PLACES = {"counter": (4.0, 2.0), "atm": (8.0, -1.0), "exit": (0.0, -5.0), "manager": (6.0, 4.2)}
ROBOT_RADIUS = 0.32


def test_angle_diff_wraps_around():
    assert angle_diff(0.1, -0.1) == pytest.approx(0.2)
    assert angle_diff(math.pi - 0.1, -math.pi + 0.1) == pytest.approx(-0.2)


def test_yaw_from_quaternion():
    q = SimpleNamespace(x=0.0, y=0.0, z=math.sin(math.pi / 4), w=math.cos(math.pi / 4))
    assert yaw_from_quaternion(q) == pytest.approx(math.pi / 2)


def test_every_place_has_room_for_the_robot():
    for name, (x, y) in PLACES.items():
        for obj, cx, cy, sx, sy, *rest in FURNITURE + WALLS:
            gap_x = abs(x - cx) - sx / 2
            gap_y = abs(y - cy) - sy / 2
            assert max(gap_x, gap_y) > ROBOT_RADIUS, f"{name} is too close to {obj}"


def test_world_file_is_up_to_date():
    assert (PKG / "worlds" / "bank_branch.sdf").read_text() == make_world()


def test_urdf_builds_with_sensors():
    xacro = pytest.importorskip("xacro")
    urdf = xacro.process_file(str(PKG / "urdf" / "escortbot.urdf.xacro")).toxml()
    for needed in ("gpu_lidar", "camera", "gz-sim-diff-drive-system", "base_footprint"):
        assert needed in urdf
