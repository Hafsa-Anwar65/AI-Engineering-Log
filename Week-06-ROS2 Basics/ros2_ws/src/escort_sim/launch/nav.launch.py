"""Day 40 · Nav2 on my saved map: AMCL localisation + planner + controller.

    ros2 launch escort_sim sim.launch.py
    ros2 launch escort_sim nav.launch.py
    ros2 run escort_sim tour
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    pkg = get_package_share_directory("escort_sim")
    bringup = get_package_share_directory("nav2_bringup")
    return LaunchDescription([
        DeclareLaunchArgument("map", default_value=os.path.join(pkg, "maps", "bank_branch.yaml")),
        DeclareLaunchArgument("params_file", default_value=os.path.join(pkg, "config", "nav2_params.yaml")),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(bringup, "launch", "bringup_launch.py")),
            launch_arguments={
                "map": LaunchConfiguration("map"),
                "params_file": LaunchConfiguration("params_file"),
                "use_sim_time": "true",
                "autostart": "true",
                "use_composition": "True",      # all Nav2 servers in one process: less CPU
            }.items()),
    ])
