# 🤖 ros2_ws · My Week 6 ROS 2 Workspace

ROS 2 **Jazzy** packages I'm building this week for EscortBot's brain. Part of my [AI Engineering Log](../../README.md).

```text
ros2_ws/src/
├── escort_interfaces/        my own message types (ament_cmake)
│   ├── srv/FindDestination.srv    "where is the ATM?" -> x, y
│   └── action/Escort.action       "walk me to the ATM" -> feedback ... -> result
└── escort_basics/            my nodes (ament_python)
    ├── escort_basics/
    │   ├── people_counter.py   Day 37 · publisher   -> /people_count
    │   ├── crowd_monitor.py    Day 37 · subscriber  /people_count -> /crowd_alert
    │   ├── escort_desk.py      Day 38 · service + action server + parameters
    │   ├── escort_client.py    Day 38 · service + action client
    │   └── logic.py            plain Python logic (unit-tested)
    ├── launch/bank_demo.launch.py   Day 38 · starts everything
    ├── config/escort_params.yaml    Day 38 · parameters
    └── test/                        4 unit tests + 2 tests that run the real nodes
```

## 🔗 The ROS graph

```text
[people_counter] --/people_count (Int32)--> [crowd_monitor] --/crowd_alert (Bool)-->

[escort_client] --/find_destination (service)--> [escort_desk]
[escort_client] --/escort (action, feedback)----> [escort_desk]
```

## ▶️ Run it

Needs **Ubuntu 24.04 + ROS 2 Jazzy** (on Windows: WSL2 with Ubuntu 24.04).

```bash
cd ros2_ws
colcon build
source install/setup.bash

# Day 37: topics
ros2 run escort_basics people_counter
ros2 run escort_basics crowd_monitor --ros-args -p threshold:=5.0
ros2 topic echo /crowd_alert

# Day 38: everything at once, then talk to it
ros2 launch escort_basics bank_demo.launch.py
ros2 service call /find_destination escort_interfaces/srv/FindDestination "{name: 'ATM'}"
ros2 action send_goal /escort escort_interfaces/action/Escort "{destination: 'atm'}" --feedback
ros2 run escort_basics escort_client counter
ros2 param set /escort_desk max_speed 5.0        # refused: must be <= 1.2 m/s

# record and replay
ros2 bag record -o bags/crowd_bag /people_count /crowd_alert
ros2 bag play bags/crowd_bag

# tests
cd src/escort_basics && python3 -m pytest -v test
```

`build/`, `install/`, `log/` and `bags/` are git-ignored.
