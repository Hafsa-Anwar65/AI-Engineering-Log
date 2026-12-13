"""Day 40 · Drive a fixed loop through the branch so slam_toolbox can build the map.

No Nav2 yet (there is no map!), so this is a tiny go-to-point controller on /odom:
turn towards the next point, drive, and spin 360 degrees at each stop so the
lidar sees every wall.
"""
import math

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node

# open floor only: these straight lines miss the pillars and furniture
LOOP = [(0.0, 0.0), (4.0, 0.0), (8.0, 0.5), (4.0, -4.0), (0.0, -4.0), (0.0, 0.0)]


def yaw_from_quaternion(q) -> float:
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def angle_diff(a: float, b: float) -> float:
    """Smallest signed difference a - b, in (-pi, pi]."""
    return math.atan2(math.sin(a - b), math.cos(a - b))


class Explorer(Node):
    def __init__(self):
        super().__init__("explorer")
        self.pub = self.create_publisher(Twist, "cmd_vel", 10)
        self.create_subscription(Odometry, "odom", self.on_odom, 10)
        self.pose = None
        self.targets = list(LOOP[1:])
        self.state, self.spun, self.last_yaw = "spin", 0.0, None
        self.create_timer(0.05, self.step)

    def on_odom(self, msg):
        p = msg.pose.pose
        self.pose = (p.position.x, p.position.y, yaw_from_quaternion(p.orientation))

    def step(self):
        if self.pose is None:
            return
        x, y, yaw = self.pose
        cmd = Twist()
        if self.state == "spin":                         # one full turn on the spot
            if self.last_yaw is not None:
                self.spun += abs(angle_diff(yaw, self.last_yaw))
            self.last_yaw = yaw
            cmd.angular.z = 0.6
            if self.spun >= 2 * math.pi:
                self.state, self.spun, self.last_yaw = "drive", 0.0, None
                if not self.targets:
                    self.get_logger().info("Loop finished: save the map now")
                    self.pub.publish(Twist())
                    raise SystemExit
                self.get_logger().info(f"Driving to {self.targets[0]}")
        else:
            tx, ty = self.targets[0]
            dist = math.hypot(tx - x, ty - y)
            err = angle_diff(math.atan2(ty - y, tx - x), yaw)
            if dist < 0.15:
                self.targets.pop(0)
                self.state = "spin"
            elif abs(err) > 0.3:                         # face the target first
                cmd.angular.z = 0.8 if err > 0 else -0.8
            else:
                cmd.linear.x = min(0.4, 0.6 * dist)
                cmd.angular.z = 1.5 * err
        self.pub.publish(cmd)


def main(args=None):
    rclpy.init(args=args)
    node = Explorer()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        node.pub.publish(Twist())
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
