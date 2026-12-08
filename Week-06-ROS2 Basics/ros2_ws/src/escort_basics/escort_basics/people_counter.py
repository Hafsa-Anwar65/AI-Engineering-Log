"""Day 37 · Publisher: publishes how many people the robot sees on /people_count.

For now the count is simulated. On Day 41 this node gets replaced by my YOLO
detector, and nothing else has to change: that is the point of topics.
"""
import random

import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32

from escort_basics.logic import simulate_people


class PeopleCounter(Node):
    def __init__(self):
        super().__init__("people_counter")                       # node name in the ROS graph
        self.declare_parameter("rate_hz", 2.0)
        self.declare_parameter("seed", 37)
        rate = self.get_parameter("rate_hz").value
        self.rng = random.Random(self.get_parameter("seed").value)
        self.count = 3
        # topic name, message type, queue size (how many messages to buffer)
        self.pub = self.create_publisher(Int32, "people_count", 10)
        self.timer = self.create_timer(1.0 / rate, self.tick)  # call tick() rate_hz times a second
        self.get_logger().info(f"Publishing /people_count at {rate} Hz")

    def tick(self):
        self.count = simulate_people(self.rng, self.count)
        msg = Int32()
        msg.data = self.count
        self.pub.publish(msg)
        self.get_logger().debug(f"people: {msg.data}")


def main(args=None):
    rclpy.init(args=args)
    node = PeopleCounter()
    try:
        rclpy.spin(node)                                       # keep the node alive, run callbacks
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
