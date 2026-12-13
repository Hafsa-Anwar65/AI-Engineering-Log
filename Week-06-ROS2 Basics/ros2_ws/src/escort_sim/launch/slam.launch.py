"""Day 40 · Build a map with slam_toolbox while the robot drives around.

    ros2 launch escort_sim sim.launch.py
    ros2 launch escort_sim slam.launch.py
    ros2 run escort_sim explore                       # drives a fixed loop through the branch
    ros2 run nav2_map_server map_saver_cli -f maps/bank_branch

slam_toolbox is a lifecycle node in Jazzy (it must be configured, then
activated), so I reuse its own launch file, which does that for me.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource


def generate_launch_description():
    params = os.path.join(get_package_share_directory("escort_sim"), "config", "slam_params.yaml")
    slam = os.path.join(get_package_share_directory("slam_toolbox"), "launch", "online_async_launch.py")
    return LaunchDescription([
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(slam),
            launch_arguments={"slam_params_file": params, "use_sim_time": "true", "autostart": "true"}.items()),
    ])
