"""Day 39 · Start Gazebo with the bank branch, spawn EscortBot, bridge its topics to ROS 2.

    ros2 launch escort_sim sim.launch.py                    # with the Gazebo window
    ros2 launch escort_sim sim.launch.py headless:=true     # no window (server only)
    ros2 launch escort_sim sim.launch.py people:=false      # no people (works offline)
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

# People from Gazebo Fuel (downloaded once, then cached in ~/.gz/fuel)
FUEL = "https://fuel.gazebosim.org/1.0/OpenRobotics/models/"
PEOPLE = [  # model, x, y, yaw: customers waiting at the counter and the ATM, one near the door
    ("Casual female", 3.6, 2.9, -1.57),
    ("Standing person", 4.6, 2.9, -1.57),
    ("Standing person", 9.5, -0.3, 3.14),
    ("Casual female", 0.8, -4.2, 1.57),
]


def generate_launch_description():
    pkg = get_package_share_directory("escort_sim")
    world = os.path.join(pkg, "worlds", "bank_branch.sdf")
    xacro_file = os.path.join(pkg, "urdf", "escortbot.urdf.xacro")
    headless = LaunchConfiguration("headless")
    people = LaunchConfiguration("people")

    robot_description = ParameterValue(Command(["xacro ", xacro_file]), value_type=str)
    gz_args = PythonExpression(["'-r -s --headless-rendering " + world + "' if '", headless,
                                "' == 'true' else '-r " + world + "'"])

    actions = [
        DeclareLaunchArgument("headless", default_value="false"),
        DeclareLaunchArgument("people", default_value="true"),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                get_package_share_directory("ros_gz_sim"), "launch", "gz_sim.launch.py")),
            launch_arguments={"gz_args": gz_args, "on_exit_shutdown": "true"}.items()),
        # publishes the fixed TF frames of the URDF (base_link -> lidar_link, camera_link, ...)
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             parameters=[{"robot_description": robot_description, "use_sim_time": True}]),
        # put the robot into the world
        Node(package="ros_gz_sim", executable="create",
             arguments=["-name", "escortbot", "-topic", "robot_description", "-x", "0", "-y", "0", "-z", "0.05"]),
        # Gazebo topics <-> ROS 2 topics
        Node(package="ros_gz_bridge", executable="parameter_bridge",
             parameters=[{"config_file": os.path.join(pkg, "config", "bridge.yaml"), "use_sim_time": True}]),
    ]
    for i, (model, x, y, yaw) in enumerate(PEOPLE):
        actions.append(Node(package="ros_gz_sim", executable="create", condition=IfCondition(people),
                            arguments=["-name", f"person_{i}", "-file", FUEL + model,
                                       "-x", str(x), "-y", str(y), "-z", "0", "-Y", str(yaw)]))
    return LaunchDescription(actions)
