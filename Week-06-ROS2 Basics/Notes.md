# 📝 Week 6 · ROS 2 for the AI Brain

> My notes, in my own words. One section per day.

**Days this week:**
[Day 37](#-day-37--ros-2-basics-nodes-topics-packages) ·
[Day 38](#-day-38--services-actions-parameters-launch-rosbag) ·
Day 39 · Day 40 · Day 41 · Day 42 · Day 43

**Code:** everything lives in one ROS 2 workspace: [`ros2_ws/`](./ros2_ws/) (ROS 2 Jazzy)

---

## 📅 Day 37 · ROS 2 Basics: Nodes, Topics, Packages

**Date:** Dec 7, 2026
**Code:** [`people_counter.py`](./ros2_ws/src/escort_basics/escort_basics/people_counter.py) · [`crowd_monitor.py`](./ros2_ws/src/escort_basics/escort_basics/crowd_monitor.py)

### 1. What ROS 2 Is

Not an operating system: a way for many small programs (**nodes**) to talk to each other. A robot = camera node + detector node + planner node + motor node, all running at the same time.

| Word | Meaning | My example |
|---|---|---|
| **Node** | One program with one job | `people_counter`, `crowd_monitor` |
| **Topic** | A named channel, many-to-many, fire and forget | `/people_count` |
| **Message** | The data type on a topic | `std_msgs/msg/Int32` (`int32 data`) |
| **Publisher** | Sends on a topic | `create_publisher(Int32, "people_count", 10)` |
| **Subscriber** | Receives, runs a callback per message | `create_subscription(Int32, "people_count", self.on_count, 10)` |

### 2. My First Two Nodes

```text
[people_counter] --/people_count (Int32, 2 Hz)--> [crowd_monitor] --/crowd_alert (Bool)-->
```

```python
class PeopleCounter(Node):
    def __init__(self):
        super().__init__("people_counter")
        self.pub = self.create_publisher(Int32, "people_count", 10)   # 10 = queue size
        self.timer = self.create_timer(0.5, self.tick)                 # 2 times a second

    def tick(self):
        self.pub.publish(Int32(data=self.count))

rclpy.init(); rclpy.spin(PeopleCounter())    # spin = keep running callbacks
```

- `crowd_monitor` smooths the count with a moving average (window 5) so one jumpy frame doesn't trigger an alert, and only **logs when the state changes**
- The count is fake for now. On Day 41 my **YOLO detector** publishes to the same topic and `crowd_monitor` doesn't change at all. That's the power of topics: nodes don't know who's on the other end

What I saw:

```text
[crowd_monitor]: 4 people (avg 4.0) -> clear
[crowd_monitor]: 8 people (avg 5.4) -> CROWDED, slow down
```

### 3. Workspaces, Packages, colcon

```text
ros2_ws/                 <- workspace
└── src/
    ├── escort_interfaces/   ament_cmake package (message types)
    └── escort_basics/       ament_python package (my nodes)
        ├── package.xml      name, dependencies
        └── setup.py         entry_points: "people_counter = escort_basics.people_counter:main"
```

```bash
colcon build                    # builds every package in src/ -> build/ install/ log/
source install/setup.bash       # tell this terminal where my packages are (every new terminal!)
ros2 run escort_basics people_counter
```

### 4. Looking at a Running System

| Command | What it showed |
|---|---|
| `ros2 node list` | `/crowd_monitor`, `/people_counter` |
| `ros2 topic list -t` | `/people_count [std_msgs/msg/Int32]`, `/crowd_alert [std_msgs/msg/Bool]` |
| `ros2 topic echo /people_count --once` | `data: 12` |
| `ros2 topic hz /people_count` | `average rate: 2.000` ✅ |
| `ros2 node info /crowd_monitor` | Subscribes `/people_count`, publishes `/crowd_alert` |
| `ros2 interface show std_msgs/msg/Int32` | `int32 data` |

> 💡 ROS 1 (my lab, Noetic) needed `roscore` running first. ROS 2 has **no master**: nodes find each other on the network by themselves (DDS). `ROS_DOMAIN_ID` keeps different robots on the same Wi-Fi apart.

---

## 📅 Day 38 · Services, Actions, Parameters, Launch, rosbag

**Date:** Dec 8, 2026
**Code:** [`escort_desk.py`](./ros2_ws/src/escort_basics/escort_basics/escort_desk.py) · [`escort_client.py`](./ros2_ws/src/escort_basics/escort_basics/escort_client.py) · [`bank_demo.launch.py`](./ros2_ws/src/escort_basics/launch/bank_demo.launch.py) · [`escort_params.yaml`](./ros2_ws/src/escort_basics/config/escort_params.yaml) · [`escort_interfaces/`](./ros2_ws/src/escort_interfaces/)

### 1. Three Ways Nodes Talk

| | Topic | Service | Action |
|---|---|---|---|
| Pattern | Stream, one-way | Request → response | Goal → feedback... → result |
| Waits for an answer? | No | Yes, a quick one | Yes, a long one, can **cancel** |
| EscortBot example | `/people_count` | "Where is the ATM?" | "Walk me to the ATM" |

### 2. My Own Message Types

```text
# srv/FindDestination.srv         # action/Escort.action
string name                       string destination
---                               ---
bool found                        bool success
float64 x                         float64 total_seconds
float64 y                         string message
string message                    ---
                                  float64 distance_remaining
                                  float64 progress
```

Custom types need their own **ament_cmake** package (`rosidl_generate_interfaces`); `colcon build` turns them into Python classes.

### 3. Service + Action Server

```python
self.srv = self.create_service(FindDestination, "find_destination", self.find)
self.action = ActionServer(self, Escort, "escort", execute_callback=self.execute,
                           goal_callback=self.on_goal, cancel_callback=self.on_cancel)
```

- `on_goal` **rejects** unknown places (`vault` → "Goal was rejected")
- `execute` publishes feedback every step and checks `is_cancel_requested`
- **MultiThreadedExecutor + ReentrantCallbackGroup**: the service can answer while an escort is running

```text
$ ros2 service call /find_destination escort_interfaces/srv/FindDestination "{name: 'ATM'}"
FindDestination_Response(found=True, x=8.0, y=-1.0, message='ATM is at (8.0, -1.0)')

$ ros2 run escort_basics escort_client counter
Service said: counter is at (4.0, 2.0)
 26% · 3.3 m to go
 53% · 2.1 m to go
100% · 0.0 m to go
Result: success=True, 5.6s walk
```

### 4. Parameters

Settings you change **without editing code**: from YAML, the launch file, or live.

```python
self.declare_parameter("max_speed", 0.8)
self.add_on_set_parameters_callback(self.check_params)   # my safety check
```

```text
$ ros2 param set /escort_desk max_speed 5.0
Setting parameter failed: max_speed must be in (0, 1.2]     <- a robot next to a customer must not run
$ ros2 param set /escort_desk max_speed 1.0
Set parameter successful
```

ROS parameters can't be dictionaries, so destinations are 3 parallel lists (`destination_names`, `destination_x`, `destination_y`) turned into a dict in `logic.py`.

### 5. Launch Files

One command starts all 3 nodes with their parameters:

```bash
ros2 launch escort_basics bank_demo.launch.py threshold:=4.0
```

```python
Node(package="escort_basics", executable="crowd_monitor",
     parameters=[params_yaml, {"threshold": LaunchConfiguration("threshold")}])  # later wins
```

### 6. rosbag

Record real topics once, replay them later to test without the robot:

```text
$ ros2 bag record -o bags/crowd_bag /people_count /crowd_alert
$ ros2 bag info bags/crowd_bag
Storage id: mcap    Duration: 5.5s    Messages: 24
/crowd_alert  Bool  12    /people_count  Int32  12
$ ros2 bag play bags/crowd_bag
```

`rqt_graph` draws the node/topic picture, and `rqt` has plugins to plot topics and change parameters with a GUI.

### 7. Tests

`python3 -m pytest test` → **6 passed**: 4 for `logic.py`, and 2 that start the real nodes in one process (topic chain raises the alert; service, unsafe-speed refusal, action with feedback, rejected goal).

### 🛠️ What I Built

| Day | Built |
|---|---|
| 37 | `people_counter` (publisher) + `crowd_monitor` (subscriber + publisher), workspace + package |
| 38 | Custom `.srv` + `.action`, `escort_desk` (service, action, safe parameters), client, launch file, YAML config, rosbag, 6 tests |

---
