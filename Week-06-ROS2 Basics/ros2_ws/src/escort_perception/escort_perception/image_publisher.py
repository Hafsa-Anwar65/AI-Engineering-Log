"""Day 41 · Test helper: publish an image file (or a folder of images) as a camera.

Lets me test the detector without Gazebo or a real camera:
    ros2 run escort_perception image_publisher --ros-args -p path:=/path/to/photo.jpg
"""
from pathlib import Path

import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image


class ImagePublisher(Node):
    def __init__(self):
        super().__init__("image_publisher")
        self.declare_parameter("path", "")
        self.declare_parameter("rate_hz", 2.0)
        p = Path(self.get_parameter("path").value)
        files = sorted(f for f in p.glob("*") if f.suffix.lower() in {".jpg", ".png"}) if p.is_dir() else [p]
        self.frames = [cv2.imread(str(f)) for f in files]
        if not self.frames or any(f is None for f in self.frames):
            raise RuntimeError(f"Could not read images from '{p}'")
        self.bridge, self.i = CvBridge(), 0
        self.pub = self.create_publisher(Image, "camera/image_raw", 10)
        self.create_timer(1.0 / self.get_parameter("rate_hz").value, self.tick)
        self.get_logger().info(f"Publishing {len(self.frames)} image(s) on /camera/image_raw")

    def tick(self):
        msg = self.bridge.cv2_to_imgmsg(self.frames[self.i % len(self.frames)], encoding="bgr8")
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "camera_optical_link"
        self.pub.publish(msg)
        self.i += 1


def main(args=None):
    rclpy.init(args=args)
    node = ImagePublisher()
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
