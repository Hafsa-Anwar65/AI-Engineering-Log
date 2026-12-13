"""Day 40/42 · Send EscortBot to the counter, the ATM and the exit using Nav2, from Python.

    ros2 run escort_sim tour                         # counter -> atm -> exit
    ros2 run escort_sim tour --ros-args -p stops:="['atm','manager']"

Places come from escort_basics/config/escort_params.yaml, the same list the
escort_desk service answers with, so there is one source of truth.
"""
import json
import math
import os
import time

import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult
from std_msgs.msg import Int32

DEFAULT_STOPS = ["counter", "atm", "exit"]


def load_places() -> dict:
    path = os.path.join(get_package_share_directory("escort_basics"), "config", "escort_params.yaml")
    p = yaml.safe_load(open(path))["escort_desk"]["ros__parameters"]
    return {n: (x, y) for n, x, y in zip(p["destination_names"], p["destination_x"], p["destination_y"])}


def make_pose(nav, x, y, yaw=0.0) -> PoseStamped:
    pose = PoseStamped()
    pose.header.frame_id = "map"
    pose.header.stamp = nav.get_clock().now().to_msg()
    pose.pose.position.x, pose.pose.position.y = float(x), float(y)
    pose.pose.orientation.z, pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    return pose


def main():
    rclpy.init()
    nav = BasicNavigator()
    nav.declare_parameter("stops", DEFAULT_STOPS)
    nav.declare_parameter("goal_timeout", 120.0)
    stops = list(nav.get_parameter("stops").value)
    timeout = nav.get_parameter("goal_timeout").value
    places = load_places()

    # how many people the detector sees on the way (Day 41 node; optional)
    seen = []
    nav.create_subscription(Int32, "people_count", lambda m: seen.append(m.data), 10)

    nav.setInitialPose(make_pose(nav, 0.0, 0.0))   # robot starts at the origin of the map
    nav.waitUntilNav2Active()                       # waits for AMCL + all Nav2 servers

    report = []
    for name in stops:
        x, y = places[name]
        seen.clear()
        nav.get_logger().info(f"Going to {name} at ({x}, {y})")
        t0 = time.time()
        nav.goToPose(make_pose(nav, x, y))
        last, path = 0.0, []
        while not nav.isTaskComplete():
            fb = nav.getFeedback()
            if fb:
                pos = fb.current_pose.pose.position
                path.append((round(pos.x, 2), round(pos.y, 2)))
            if fb and time.time() - last > 3.0:
                last = time.time()
                nav.get_logger().info(f"  {fb.distance_remaining:.1f} m to go")
            if time.time() - t0 > timeout:
                nav.cancelTask()
        result = nav.getResult()
        ok = result == TaskResult.SUCCEEDED
        report.append({"stop": name, "reached": ok, "seconds": round(time.time() - t0, 1),
                       "max_people_seen": max(seen) if seen else None, "path": path[::5]})
        nav.get_logger().info(f"{name}: {'reached ✅' if ok else 'FAILED ❌ ' + str(result)} "
                              f"in {report[-1]['seconds']}s")

    reached = sum(r["reached"] for r in report)
    nav.get_logger().info(f"Tour done: {reached}/{len(report)} stops reached")
    print(json.dumps([{k: v for k, v in r.items() if k != "path"} for r in report], indent=2))
    with open("tour_report.json", "w") as f:
        json.dump(report, f, indent=2)
    rclpy.shutdown()


if __name__ == "__main__":
    main()
