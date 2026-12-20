"""Day 49 · ROS 2 <-> Brain API bridge node.

    /visitor_text (String)  ─┐
    /people_count (Int32)   ─┴─> [brain_bridge] ── POST /v0/interact ──> Brain API (FastAPI + SQLite)
                                       │ <── {"action": "escort", "destination": "atm", "say": ...}
                                       ├─> /brain/say     (String)   what the robot should say
                                       ├─> /brain/action  (String)   the full decision as JSON
                                       └─> /escort action (Day 38)   walk the visitor there,
                                           then POST /v0/visits/{id}/complete

    ros2 run escort_brain_bridge brain_bridge --ros-args -p api_url:=http://127.0.0.1:8000
    ros2 topic pub --once /visitor_text std_msgs/msg/String "{data: 'I need the ATM'}"
"""
import json
import os
import threading

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from std_msgs.msg import Int32, String

from escort_brain_bridge.api_client import BrainAPIError, BrainClient
from escort_interfaces.action import Escort

OFFLINE_SAY = "Sorry, I can't reach my brain right now. Please ask a staff member."


class BrainBridge(Node):
    def __init__(self):
        super().__init__("brain_bridge")
        self.declare_parameter("api_url", "http://127.0.0.1:8000")
        self.declare_parameter("robot_id", "escortbot-01")
        self.declare_parameter("use_escort_action", True)
        # the key is NOT a parameter (parameters are visible to anyone on the network): env only
        self.api = BrainClient(self.get_parameter("api_url").value,
                               os.environ.get("BRAIN_API_KEY", "dev-robot-key"))
        self.people = 0
        self.busy = False

        self.create_subscription(Int32, "people_count", self.on_people, 10)
        self.create_subscription(String, "visitor_text", self.on_text, 10)
        self.say_pub = self.create_publisher(String, "brain/say", 10)
        self.action_pub = self.create_publisher(String, "brain/action", 10)
        self.escort = ActionClient(self, Escort, "escort")
        self.get_logger().info(f"Bridge ready, brain at {self.get_parameter('api_url').value}")

    def on_people(self, msg: Int32):
        self.people = msg.data

    def on_text(self, msg: String):
        if self.busy:
            self.say("One moment please, I'm helping someone.")
            return
        self.busy = True
        # HTTP can be slow: do it in a thread so this node keeps handling messages
        threading.Thread(target=self.ask_brain, args=(msg.data, self.people), daemon=True).start()

    def ask_brain(self, text: str, people: int):
        try:
            d = self.api.interact(self.get_parameter("robot_id").value, text, people)
        except BrainAPIError as err:
            self.get_logger().error(str(err))
            self.say(OFFLINE_SAY)
            self.busy = False
            return
        self.get_logger().info(f"'{text}' ({people} people) -> {d['action']} {d['destination'] or ''}")
        self.action_pub.publish(String(data=json.dumps(d)))
        self.say(d["say"])
        if d["action"] == "escort" and self.get_parameter("use_escort_action").value:
            self.start_escort(d)
        else:
            self.busy = False

    def start_escort(self, d: dict):
        if not self.escort.wait_for_server(timeout_sec=3.0):
            self.get_logger().warn("No /escort action server: can't walk the visitor")
            self.finish(d["visit_id"], False)
            return
        goal = Escort.Goal(destination=d["destination"])
        future = self.escort.send_goal_async(goal)
        future.add_done_callback(lambda f: self.on_goal(f, d["visit_id"]))

    def on_goal(self, future, visit_id: int):
        handle = future.result()
        if not handle.accepted:
            self.finish(visit_id, False)
            return
        handle.get_result_async().add_done_callback(
            lambda f: self.finish(visit_id, f.result().result.success))

    def finish(self, visit_id: int, success: bool):
        try:
            self.api.complete(visit_id, success)
            self.get_logger().info(f"Visit {visit_id} {'done ✅' if success else 'failed ❌'}")
        except BrainAPIError as err:
            self.get_logger().error(str(err))
        self.busy = False

    def say(self, text: str):
        self.say_pub.publish(String(data=text))


def main(args=None):
    rclpy.init(args=args)
    node = BrainBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
