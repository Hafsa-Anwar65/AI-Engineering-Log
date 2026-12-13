"""Day 42 · The whole demo in one command: Gazebo bank + EscortBot + Nav2 + my YOLO detector.

    ros2 launch escort_sim bank_demo.launch.py              # then, in a 2nd terminal:
    ros2 run escort_sim tour                                # counter -> ATM -> exit

    ros2 launch escort_sim bank_demo.launch.py headless:=true model:=/path/to/best.pt
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def include(pkg, name, args):
    path = os.path.join(get_package_share_directory(pkg), "launch", name)
    return IncludeLaunchDescription(PythonLaunchDescriptionSource(path), launch_arguments=args.items())


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("headless", default_value="false"),
        DeclareLaunchArgument("people", default_value="true"),
        DeclareLaunchArgument("model", default_value="yolo11n.pt"),
        include("escort_sim", "sim.launch.py",
                {"headless": LaunchConfiguration("headless"), "people": LaunchConfiguration("people")}),
        # give Gazebo a head start so /clock and /scan exist before Nav2 and YOLO start
        TimerAction(period=10.0, actions=[include("escort_sim", "nav.launch.py", {})]),
        TimerAction(period=12.0, actions=[
            include("escort_perception", "detector.launch.py", {"model": LaunchConfiguration("model")})]),
    ])
