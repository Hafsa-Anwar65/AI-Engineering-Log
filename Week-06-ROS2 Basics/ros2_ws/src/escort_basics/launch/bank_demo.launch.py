"""Day 38 · One command starts all my nodes with their parameters.

    ros2 launch escort_basics bank_demo.launch.py
    ros2 launch escort_basics bank_demo.launch.py threshold:=4.0
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    params = os.path.join(get_package_share_directory("escort_basics"), "config", "escort_params.yaml")
    threshold = LaunchConfiguration("threshold")
    return LaunchDescription([
        DeclareLaunchArgument("threshold", default_value="6.0", description="crowd alert level"),
        Node(package="escort_basics", executable="people_counter", parameters=[params]),
        Node(package="escort_basics", executable="crowd_monitor",
             parameters=[params, {"threshold": threshold}]),     # later entries override earlier ones
        Node(package="escort_basics", executable="escort_desk", parameters=[params], output="screen"),
    ])
