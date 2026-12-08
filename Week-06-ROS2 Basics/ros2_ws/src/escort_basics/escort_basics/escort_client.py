"""Day 38 · Client: asks the desk where a place is (service), then asks to be
walked there (action) and prints the feedback.

    ros2 run escort_basics escort_client atm
"""
import sys

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node

from escort_interfaces.action import Escort
from escort_interfaces.srv import FindDestination


class EscortClient(Node):
    def __init__(self):
        super().__init__("escort_client")
        self.find_cli = self.create_client(FindDestination, "find_destination")
        self.escort_cli = ActionClient(self, Escort, "escort")
        self.last_logged = -1

    def ask(self, place: str):
        if not self.find_cli.wait_for_service(timeout_sec=5.0):
            raise RuntimeError("escort_desk is not running")
        req = FindDestination.Request()
        req.name = place
        future = self.find_cli.call_async(req)                 # never block inside a node
        rclpy.spin_until_future_complete(self, future)
        return future.result()

    def escort(self, place: str):
        self.escort_cli.wait_for_server(timeout_sec=5.0)
        goal = Escort.Goal()
        goal.destination = place
        send = self.escort_cli.send_goal_async(goal, feedback_callback=self.on_feedback)
        rclpy.spin_until_future_complete(self, send)
        handle = send.result()
        if not handle.accepted:
            self.get_logger().warn("Goal rejected")
            return None
        done = handle.get_result_async()
        rclpy.spin_until_future_complete(self, done)
        return done.result().result

    def on_feedback(self, msg):
        pct = int(msg.feedback.progress * 100)
        if pct // 25 != self.last_logged:                    # log every 25%
            self.last_logged = pct // 25
            self.get_logger().info(f"{pct:3d}% · {msg.feedback.distance_remaining:.1f} m to go")


def main(args=None):
    place = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "atm"
    rclpy.init(args=args)
    node = EscortClient()
    try:
        answer = node.ask(place)
        node.get_logger().info(f"Service said: {answer.message}")
        if answer.found:
            result = node.escort(place)
            if result:
                node.get_logger().info(f"Result: success={result.success}, "
                                       f"{result.total_seconds:.1f}s walk · {result.message}")
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
