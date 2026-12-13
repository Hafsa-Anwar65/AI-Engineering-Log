# 📝 Week 6 · ROS 2 for the AI Brain

> My notes, in my own words. One section per day.

**Days this week:**
[Day 37](#-day-37--ros-2-basics-nodes-topics-packages) ·
[Day 38](#-day-38--services-actions-parameters-launch-rosbag) ·
[Day 39](#-day-39--gazebo-robot-model-bank-world-sensors) ·
[Day 40](#-day-40--nav2-mapping-localisation-goals-from-python) ·
[Day 41](#-day-41--my-yolo-detector-as-a-ros-2-node) ·
[Day 42](#-day-42--build-the-bank-demo) ·
[Day 43](#-day-43--gate-1-check--phase-2-plan)

**Code:** everything lives in one ROS 2 workspace: [`ros2_ws/`](./ros2_ws/) (ROS 2 Jazzy + Gazebo Harmonic)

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

## 📅 Day 39 · Gazebo: Robot Model, Bank World, Sensors

**Date:** Dec 9, 2026
**Code:** [`escortbot.urdf.xacro`](./ros2_ws/src/escort_sim/urdf/escortbot.urdf.xacro) · [`make_world.py`](./ros2_ws/src/escort_sim/worlds/make_world.py) · [`sim.launch.py`](./ros2_ws/src/escort_sim/launch/sim.launch.py) · [`bridge.yaml`](./ros2_ws/src/escort_sim/config/bridge.yaml)

### 1. URDF: Describing the Robot

**URDF** = links (rigid parts) + joints (how they connect). **xacro** = URDF with variables and macros, so I write the wheel once and use it twice.

| Part | What | Why |
|---|---|---|
| `base_footprint` | The robot's spot on the floor | Nav2 plans with this frame |
| `base_link` | 0.50 x 0.40 m box, 15 kg | The body |
| 2 wheels + 2 casters | Differential drive | Turns on the spot (good in a crowded branch) |
| `lidar_link` | 360°, 12 m, 10 Hz | Mapping + avoiding obstacles |
| `camera_link` on a mast | 640x480, 1.1 m high | Sees people at eye height, for YOLO |

`check_urdf` → **Valid** ✅, with this TF tree:

```text
base_footprint -> base_link -> left_wheel, right_wheel, front_caster, back_caster,
                               lidar_link, mast_link -> camera_link -> camera_optical_link
```

Every link needs mass + inertia or the physics engine misbehaves, so I wrote `box_inertia` / `cylinder_inertia` macros.

### 2. The Bank Branch World

A 14 x 12 m room in SDF: teller counter, ATM, manager's desk, waiting bench, 2 pillars and a door in the south wall. I generate the SDF from a small Python table ([`make_world.py`](./ros2_ws/src/escort_sim/worlds/make_world.py)), so moving the ATM is a one-line change.

### 3. Gazebo ↔ ROS 2

Gazebo has its own topics. `ros_gz_bridge` copies them across:

| Gazebo → ROS 2 | ROS 2 → Gazebo |
|---|---|
| `/scan`, `/camera/image_raw`, `/odom`, `/tf`, `/clock` | `/cmd_vel` |

`use_sim_time: true` everywhere: time comes from Gazebo's `/clock`, not my laptop's clock.

What the robot sees from the start position (ATM ahead, counter left, pillar right):

![Day 39 camera](./day39_camera.png)

| Check | Result |
|---|---|
| `/scan` | **10 Hz**, 360 points, distances match the room (east wall 10.8 m, west wall 3.0 m, door = `inf`) |
| `/camera/image_raw` | 640x480 at ~5 Hz (software rendering, no GPU) |
| Drive forward 0.5 m/s | Moved 1.4 m in `/odom` ✅ |

### 4. Bugs I Hit (and Fixed)

| Bug | Cause | Fix |
|---|---|---|
| Odometry wrong by **0.5 rad** after one spin | Cylinder wheel collisions slip in Gazebo's physics | Sphere collisions for the wheels: odom now matches the true pose |
| Lidar sees the robot's own mast | `gpu_lidar` hits visuals too | `min range` 0.35 m |

> 💡 Bad odometry ruined my first map (Day 40), so I **measured** odom against Gazebo's true pose (`gz model -m escortbot -p`) instead of guessing.

---

## 📅 Day 40 · Nav2: Mapping, Localisation, Goals from Python

**Date:** Dec 10, 2026
**Code:** [`slam.launch.py`](./ros2_ws/src/escort_sim/launch/slam.launch.py) · [`explore.py`](./ros2_ws/src/escort_sim/escort_sim/explore.py) · [`nav.launch.py`](./ros2_ws/src/escort_sim/launch/nav.launch.py) · [`nav2_params.yaml`](./ros2_ws/src/escort_sim/config/nav2_params.yaml) · [`tour.py`](./ros2_ws/src/escort_sim/escort_sim/tour.py)

### 1. SLAM = Making the Map

**S**imultaneous **L**ocalisation **A**nd **M**apping: build the map while working out where you are on it. `slam_toolbox` matches each lidar scan to the map so far.

```bash
ros2 launch escort_sim slam.launch.py
ros2 run escort_sim explore              # my tiny go-to-point driver: 5 points, a 360° spin at each
ros2 run nav2_map_server map_saver_cli -f maps/bank_branch
```

The loop took **133 s**. The map: 279 x 242 cells, 5 cm each, every wall, pillar, the ATM and the door:

![Day 40 map](./day40_map.png)

| Pixel | Meaning |
|---|---|
| White | Free |
| Black | Occupied (wall, furniture) |
| Grey | Unknown (behind the counter, outside the door) |

> ⚠️ slam_toolbox is a **lifecycle node** in Jazzy: it must be configured, then activated. My first launch started it but never activated it, so there was no `/map`. I now reuse its own launch file.

### 2. Nav2

| Piece | Job |
|---|---|
| **map_server** | Loads my saved map |
| **AMCL** | Localisation: where am I on the map? (particle filter on lidar scans) |
| **Global costmap + planner** | A path from here to the goal around walls |
| **Local costmap + controller** | Follows the path, avoids new obstacles (people!) |
| **BT navigator** | Runs it all as a behaviour tree, with recovery (spin, back up, wait) |

My changes to the default parameters: robot radius **0.32 m**, frames on `base_footprint`, and **Regulated Pure Pursuit** at 0.5 m/s instead of MPPI (far less CPU, and an escort robot should be slow and smooth).

### 3. Goals from Python

```python
nav = BasicNavigator()
nav.setInitialPose(make_pose(nav, 0.0, 0.0))
nav.waitUntilNav2Active()
nav.goToPose(make_pose(nav, 4.0, 2.0))          # the counter
while not nav.isTaskComplete():
    fb = nav.getFeedback()                       # distance_remaining, current_pose
result = nav.getResult()                         # SUCCEEDED / CANCELED / FAILED
```

The places come from Day 38's `escort_params.yaml`: one list for the service **and** for navigation.

First run: **counter ✅ 9.9 s, ATM ✅ 11.5 s, exit ✅ 23.7 s**. At the exit Gazebo said the robot was at (0.12, −4.91) for a goal of (0, −5): inside the 0.25 m tolerance.

---

## 📅 Day 41 · My YOLO Detector as a ROS 2 Node

**Date:** Dec 11, 2026
**Code:** [`people_detector.py`](./ros2_ws/src/escort_perception/escort_perception/people_detector.py) · [`detections.py`](./ros2_ws/src/escort_perception/escort_perception/detections.py) · [`image_publisher.py`](./ros2_ws/src/escort_perception/escort_perception/image_publisher.py) · [`detector.launch.py`](./ros2_ws/src/escort_perception/launch/detector.launch.py)

### 1. The Node

```text
/camera/image_raw (sensor_msgs/Image)
    -> [people_detector]  YOLO11n (or my Day 35 best.pt), person class only
    -> /people         vision_msgs/Detection2DArray   (box centre + size + score)
    -> /people_count   std_msgs/Int32                 -> Day 37's crowd_monitor, unchanged!
    -> /people/image   boxes drawn, for rqt_image_view
```

### 2. cv_bridge

ROS images and OpenCV images are different types. `cv_bridge` converts:

```python
frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")   # ROS -> NumPy array
result = self.model.predict(frame, classes=[0], conf=0.4)[0]
out = self.bridge.cv2_to_imgmsg(frame, encoding="bgr8")           # NumPy -> ROS
out.header = msg.header                     # keep the camera's timestamp + frame
```

### 3. Robot-Friendly Design

| Choice | Why |
|---|---|
| Subscribe with `qos_profile_sensor_data` (best effort) | A late frame is useless; don't queue them |
| Keep only the **newest** frame, process on a timer | If YOLO is slower than the camera, skip frames instead of falling behind |
| `model` and `conf` are parameters | Swap in my fine-tuned `best.pt` without touching code |
| Message building in `detections.py` (no YOLO) | Unit-testable in milliseconds |
| `image_publisher` test node | Test with a photo, no Gazebo or camera needed |

### 4. Results

| Test | Result |
|---|---|
| Sample street photo via `image_publisher` | 3 of the 4 people found at conf 0.4, 416 px → `/people_count = 3` |
| In Gazebo, CPU only | **~45 ms per frame** (~20 FPS), faster than the 5 Hz sim camera |
| Tests | 3 passed (2 message tests + 1 that runs the real node on a photo) |

---

## 📅 Day 42 · 🛠️ Build: The Bank Demo

**Date:** Dec 12, 2026
**Code:** [`bank_demo.launch.py`](./ros2_ws/src/escort_sim/launch/bank_demo.launch.py) · [`tour.py`](./ros2_ws/src/escort_sim/escort_sim/tour.py) · [`plot_tour.py`](./ros2_ws/src/escort_sim/escort_sim/plot_tour.py)

### 1. One Launch File for Everything

```bash
ros2 launch escort_sim bank_demo.launch.py      # Gazebo + robot + Nav2 + detector + crowd monitor
ros2 run escort_sim tour                        # counter -> ATM -> exit
ros2 run escort_sim plot_tour                   # draws the path on the map
```

`TimerAction` starts Nav2 at 10 s and the detector at 12 s, so Gazebo's `/clock` and `/scan` exist first.

### 2. The Tour

![Day 42 tour](./day42_tour.png)

| Stop | Reached | Time | Most people seen on the way |
|---|:-:|:-:|:-:|
| Counter | ✅ | 10.1 s | 1 |
| ATM | ✅ | 11.7 s | 2 |
| Exit | ✅ | 24.2 s | 1 |

**3/3 stops**, the whole tour in about a minute, with the detector running the entire time at ~45 ms per frame. Nav2 threaded between the two pillars on the way to the exit.

### 3. People in the Simulation

The launch file adds 4 people from **Gazebo Fuel** (`Casual female`, `Standing person`) next to the counter, the ATM and the door. Fuel downloads them on first run.

> ⚠️ Gazebo's simple box people are useless for testing YOLO: it was trained on real photos. Fuel's human models (or a photo on a flat panel) are what make the detector fire in simulation.

📹 Next: record a short screen video of the tour on my laptop with the Gazebo window open.

---

## 📅 Day 43 · 🏁 Gate 1 Check + Phase 2 Plan

**Date:** Dec 13, 2026
**Code:** [`gate1_check.py`](./ros2_ws/src/escort_sim/escort_sim/gate1_check.py)

### 1. Gate 1

> *My detector runs as a ROS 2 node in Gazebo and the robot reaches waypoints from Python.*

I wrote the check as code, so it isn't just my opinion:

```text
🏁 GATE 1 CHECK

  ✅ Gazebo publishes /scan (lidar)  9.5 Hz
  ✅ Gazebo publishes /camera/image_raw  5.3 Hz
  ✅ people_detector node is running
  ✅ Detector publishes /people (Detection2DArray)  5.3 Hz
  ✅ Detector publishes /people_count  5.3 Hz
  ✅ Robot reached every waypoint from Python (Nav2)  3/3: counter, atm, exit
  ✅ Detector saw people during the tour  max per stop [1, 2, 1]

GATE 1 PASSED: on to Phase 2 🚀
```

### 2. Phase 1 in Numbers (Weeks 1–6)

| Week | Highlight |
|:-:|---|
| 1 | Python from scratch, expense tracker with 9 tests |
| 2 | Linear regression from scratch with gradient descent |
| 3 | Banking intent classifier: **89.4%** on 77 intents |
| 4 | Backprop by hand = PyTorch's gradients; MLP 98.4% |
| 5 | IoU/NMS/mAP from scratch; YOLO person detector |
| 6 | ROS 2 + Gazebo + Nav2: **3/3 waypoints**, detector live in sim |

### 3. What Phase 1 Didn't Cover Yet

- People **moving** in the sim (Fuel actors walk on a path)
- Using `/people` in navigation: slow down near a crowd, wait for someone to step aside
- My **own** camera frames for the detector (they stay private)
- The real robot: my lab robot runs ROS 1 Noetic, so I need a ROS 1 ↔ ROS 2 bridge or a Jazzy install

### 4. Phase 2 Plan: APIs + LLM Engineering (Weeks 7–12)

| Week | Dates | Topic | EscortBot gets... |
|:-:|---|---|---|
| 7 | Dec 14–20 | FastAPI & Flask from the basics | **Brain API v0**: robot posts detections + visitor text, API logs visits in SQLite and replies with an action |
| 8 | Dec 21–27 | Transformers, embeddings, vector search | Semantic search over bank FAQs |
| 9 | Dec 28–Jan 3 | LangChain from the basics | First LLM chains for visitor questions |
| 10 | Jan 4–10 | RAG done properly | Answers grounded in bank documents, with an eval set |
| 11 | Jan 11–17 | LangGraph from the basics | An agent that decides: answer, escort, or call staff |
| 12 | Jan 18–24 | Evals, voice, agent reliability | **Gate 2**: RAG eval on 50 questions + agent success on 30 scenarios |

The bridge between the two phases: a ROS 2 node that sends `/people` + what the visitor says to the Brain API, and turns the answer into a Nav2 goal.

### 🛠️ What I Built This Week

| Day | Built |
|---|---|
| 37 | Publisher + subscriber nodes, colcon workspace |
| 38 | Custom .srv/.action, service + action server, safe parameters, launch, rosbag |
| 39 | EscortBot URDF (lidar + camera), bank branch world, ros_gz_bridge |
| 40 | SLAM map, Nav2 config, waypoint tour from Python |
| 41 | YOLO detector node with cv_bridge + vision_msgs |
| 42 | 🛠️ Full demo: one launch file, 3/3 stops, path plot |
| 43 | 🏁 Gate 1 check as code: **passed** |

**Tests in the workspace: 14 passed.**

---

