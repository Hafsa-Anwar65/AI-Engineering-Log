"""Day 43 · GATE 1 check: is Phase 1 really done?

Gate 1 = "my detector runs as a ROS 2 node in Gazebo and the robot reaches
waypoints from Python". Run it while bank_demo.launch.py is up and after
`ros2 run escort_sim tour` has written tour_report.json:

    ros2 run escort_sim gate1_check                 # reads ./tour_report.json
"""
import json
import sys
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, LaserScan
from std_msgs.msg import Int32
from vision_msgs.msg import Detection2DArray


class Gate1(Node):
    def __init__(self):
        super().__init__("gate1_check")
        self.count = {"scan": 0, "camera": 0, "people": 0, "people_count": 0}
        self.max_people = 0
        self.create_subscription(LaserScan, "scan", lambda m: self.hit("scan"), qos_profile_sensor_data)
        self.create_subscription(Image, "camera/image_raw", lambda m: self.hit("camera"), qos_profile_sensor_data)
        self.create_subscription(Detection2DArray, "people", self.on_people, 10)
        self.create_subscription(Int32, "people_count", lambda m: self.hit("people_count"), 10)

    def hit(self, key):
        self.count[key] += 1

    def on_people(self, msg):
        self.hit("people")
        self.max_people = max(self.max_people, len(msg.detections))


def main():
    report_file = Path(sys.argv[1] if len(sys.argv) > 1 else "tour_report.json")
    rclpy.init()
    node = Gate1()
    seconds = 10.0
    end = time.time() + seconds
    while time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.1)
    hz = {k: v / seconds for k, v in node.count.items()}
    nodes = node.get_node_names()

    checks = [
        ("Gazebo publishes /scan (lidar)", hz["scan"] > 5, f"{hz['scan']:.1f} Hz"),
        ("Gazebo publishes /camera/image_raw", hz["camera"] > 1, f"{hz['camera']:.1f} Hz"),
        ("people_detector node is running", "people_detector" in nodes, ""),
        ("Detector publishes /people (Detection2DArray)", hz["people"] > 1, f"{hz['people']:.1f} Hz"),
        ("Detector publishes /people_count", hz["people_count"] > 1, f"{hz['people_count']:.1f} Hz"),
    ]
    if report_file.exists():
        report = json.loads(report_file.read_text())
        reached = sum(r["reached"] for r in report)
        checks.append(("Robot reached every waypoint from Python (Nav2)", reached == len(report) > 0,
                       f"{reached}/{len(report)}: " + ", ".join(r["stop"] for r in report)))
        seen = [r.get("max_people_seen") or 0 for r in report]
        checks.append(("Detector saw people during the tour", max(seen, default=0) > 0, f"max per stop {seen}"))
    else:
        checks.append(("Robot reached every waypoint from Python (Nav2)", False,
                       f"no {report_file}: run `ros2 run escort_sim tour` first"))

    print("\n🏁 GATE 1 CHECK\n")
    for name, ok, detail in checks:
        print(f"  {'✅' if ok else '❌'} {name}  {detail}")
    passed = all(ok for _, ok, _ in checks)
    print(f"\n{'GATE 1 PASSED: on to Phase 2 🚀' if passed else 'GATE 1 NOT MET: extend Phase 1 by a week'}\n")
    node.destroy_node()
    rclpy.shutdown()
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
