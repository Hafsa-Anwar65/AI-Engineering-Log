# 🤖 ros2_ws · My Week 6 ROS 2 Workspace

ROS 2 **Jazzy** + **Gazebo Harmonic** packages for EscortBot's brain. Part of my [AI Engineering Log](../../README.md).

![Tour](../day42_tour.png)

```text
ros2_ws/src/
├── escort_interfaces/     my own message types (ament_cmake)
│   ├── srv/FindDestination.srv          "where is the ATM?" -> x, y
│   └── action/Escort.action             "walk me to the ATM" -> feedback ... -> result
├── escort_basics/         Days 37-38 (ament_python)
│   ├── people_counter.py, crowd_monitor.py      topics
│   ├── escort_desk.py, escort_client.py         service + action + parameters
│   └── launch/bank_demo.launch.py, config/escort_params.yaml
├── escort_sim/            Days 39-43: Gazebo + Nav2
│   ├── urdf/escortbot.urdf.xacro        diff-drive base, 2D lidar, camera on a 1.1 m mast
│   ├── worlds/bank_branch.sdf           counter, ATM, manager desk, pillars, door (make_world.py)
│   ├── maps/bank_branch.{pgm,yaml}      built with slam_toolbox
│   ├── config/                          bridge.yaml, slam_params.yaml, nav2_params.yaml
│   ├── launch/                          sim, slam, nav, bank_demo (everything)
│   └── escort_sim/                      explore.py, tour.py, plot_tour.py, gate1_check.py
├── escort_perception/     Day 41: my YOLO detector as a ROS 2 node
│   ├── people_detector.py               /camera/image_raw -> /people, /people_count, /people/image
│   └── image_publisher.py               publish a photo as a fake camera (for tests)
└── escort_brain_bridge/   Week 7 Day 49: ROS 2 <-> Brain API (FastAPI)
    └── brain_bridge.py                  /visitor_text + /people_count -> API -> /brain/say + /escort
```

## 🔗 The ROS graph (Day 42 demo)

```text
Gazebo ──/scan──────────────> slam_toolbox / AMCL ──> Nav2 ──/cmd_vel──> Gazebo
       ──/odom, /tf─────────> Nav2
       ──/camera/image_raw──> [people_detector] ──/people (Detection2DArray)──>
                                                ──/people_count──> [crowd_monitor] ──/crowd_alert──>
[tour.py] ──NavigateToPose──> Nav2           (counter -> ATM -> exit)
```

## ▶️ Run it

Needs **Ubuntu 24.04 + ROS 2 Jazzy + Gazebo Harmonic** (on Windows: WSL2 with Ubuntu 24.04):

```bash
sudo apt install ros-jazzy-ros-gz ros-jazzy-nav2-bringup ros-jazzy-slam-toolbox \
  ros-jazzy-nav2-simple-commander ros-jazzy-cv-bridge ros-jazzy-vision-msgs ros-jazzy-xacro
pip install ultralytics

cd ros2_ws && colcon build && source install/setup.bash

# Day 39: the robot in the bank
ros2 launch escort_sim sim.launch.py

# Day 40: make a map, then navigate on it
ros2 launch escort_sim slam.launch.py
ros2 run escort_sim explore
ros2 run nav2_map_server map_saver_cli -f src/escort_sim/maps/bank_branch

# Day 41: detector on a photo, no Gazebo needed
ros2 run escort_perception image_publisher --ros-args -p path:=photo.jpg
ros2 run escort_perception people_detector
ros2 topic echo /people_count

# Day 42: the full demo (2 terminals)
ros2 launch escort_sim bank_demo.launch.py
ros2 run escort_sim tour && ros2 run escort_sim plot_tour

# Day 43: Gate 1
ros2 run escort_sim gate1_check

# Week 7: talk to the Brain API (start it first: see Week-07 Day 49)
ros2 run escort_brain_bridge brain_bridge
ros2 topic pub --once /visitor_text std_msgs/msg/String "{data: 'I need the ATM'}"

# tests (15)
python3 -m pytest src/*/test
```

`people:=true` (default) adds 4 people from Gazebo Fuel, downloaded once. Use `people:=false` offline and `headless:=true` without a screen.

`build/`, `install/`, `log/`, `bags/`, `tour_report.json` and model weights are git-ignored.
