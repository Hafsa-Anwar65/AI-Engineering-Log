"""Day 37 · Subscriber + publisher: listens to /people_count, smooths it and
publishes /crowd_alert (True when the branch is crowded).

    /people_count (Int32) -> [crowd_monitor] -> /crowd_alert (Bool)
"""
import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, Int32

from escort_basics.logic import MovingAverage


class CrowdMonitor(Node):
    def __init__(self):
        super().__init__("crowd_monitor")
        self.declare_parameter("threshold", 6.0)
        self.declare_parameter("window", 5)
        self.threshold = self.get_parameter("threshold").value
        self.avg = MovingAverage(self.get_parameter("window").value)
        self.crowded = None
        self.sub = self.create_subscription(Int32, "people_count", self.on_count, 10)
        self.pub = self.create_publisher(Bool, "crowd_alert", 10)
        self.get_logger().info(f"Watching /people_count, alert when average >= {self.threshold}")

    def on_count(self, msg: Int32):                            # runs every time a message arrives
        mean = self.avg.add(msg.data)
        crowded = mean >= self.threshold
        out = Bool()
        out.data = crowded
        self.pub.publish(out)
        if crowded != self.crowded:                            # only log when it changes
            state = "CROWDED, slow down" if crowded else "clear"
            self.get_logger().info(f"{msg.data} people (avg {mean:.1f}) -> {state}")
            self.crowded = crowded


def main(args=None):
    rclpy.init(args=args)
    node = CrowdMonitor()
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
