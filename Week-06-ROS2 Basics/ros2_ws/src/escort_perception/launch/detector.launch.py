"""Day 41 · Detector + crowd monitor: camera -> people -> crowd alert.

    ros2 launch escort_perception detector.launch.py
    ros2 launch escort_perception detector.launch.py model:=/path/to/best.pt
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    sim = LaunchConfiguration("use_sim_time")
    return LaunchDescription([
        DeclareLaunchArgument("model", default_value="yolo11n.pt"),
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        Node(package="escort_perception", executable="people_detector", output="screen",
             parameters=[{"model": LaunchConfiguration("model"), "use_sim_time": sim}]),
        # Day 37's node, now fed by real detections instead of fake numbers
        Node(package="escort_basics", executable="crowd_monitor",
             parameters=[{"threshold": 3.0, "use_sim_time": sim}]),
    ])
