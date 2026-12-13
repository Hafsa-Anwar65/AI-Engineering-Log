"""Day 41 · My YOLO person detector as a ROS 2 node.

    /camera/image_raw (sensor_msgs/Image)
        -> [people_detector]  YOLO11n, person class only
        -> /people         (vision_msgs/Detection2DArray)  boxes + scores
        -> /people_count   (std_msgs/Int32)                feeds crowd_monitor from Day 37
        -> /people/image   (sensor_msgs/Image)             boxes drawn, for rqt_image_view

    ros2 run escort_perception people_detector
    ros2 run escort_perception people_detector --ros-args -p model:=/path/to/best.pt -p conf:=0.4
"""
import time

import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Int32
from vision_msgs.msg import Detection2DArray

from escort_perception.detections import to_detection_array

PERSON = 0      # COCO class id of 'person'


class PeopleDetector(Node):
    def __init__(self):
        super().__init__("people_detector")
        self.declare_parameter("model", "yolo11n.pt")      # or my fine-tuned best.pt from Day 35
        self.declare_parameter("conf", 0.4)
        self.declare_parameter("imgsz", 416)
        self.declare_parameter("person_class", PERSON)
        self.declare_parameter("publish_image", True)

        from ultralytics import YOLO                        # import here: slow, and only this node needs it
        self.model = YOLO(self.get_parameter("model").value)
        self.bridge = CvBridge()
        self.latest = None
        self.times = []

        # sensor_data QoS = best effort, keep only the newest frames: an old frame is useless to a robot
        self.create_subscription(Image, "camera/image_raw", self.on_image, qos_profile_sensor_data)
        self.pub_dets = self.create_publisher(Detection2DArray, "people", 10)
        self.pub_count = self.create_publisher(Int32, "people_count", 10)
        self.pub_img = self.create_publisher(Image, "people/image", 1)
        self.create_timer(0.02, self.process)               # detect on the newest frame, skip the rest
        self.create_timer(10.0, self.report)
        self.get_logger().info(f"Detecting people with {self.get_parameter('model').value}")

    def on_image(self, msg: Image):
        self.latest = msg                                   # just keep the newest; process() does the work

    def process(self):
        if self.latest is None:
            return
        msg, self.latest = self.latest, None
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")   # ROS Image -> OpenCV array
        t0 = time.perf_counter()
        result = self.model.predict(frame, conf=self.get_parameter("conf").value,
                                    imgsz=self.get_parameter("imgsz").value,
                                    classes=[self.get_parameter("person_class").value], verbose=False)[0]
        self.times.append(time.perf_counter() - t0)
        boxes = result.boxes.xyxy.tolist()
        scores = result.boxes.conf.tolist()

        self.pub_dets.publish(to_detection_array(msg.header, boxes, scores))
        self.pub_count.publish(Int32(data=len(boxes)))
        if self.get_parameter("publish_image").value:
            for (x1, y1, x2, y2), s in zip(boxes, scores):
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (128, 118, 15), 2)
                cv2.putText(frame, f"person {s:.2f}", (int(x1), max(12, int(y1) - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128, 118, 15), 1)
            out = self.bridge.cv2_to_imgmsg(frame, encoding="bgr8")
            out.header = msg.header
            self.pub_img.publish(out)

    def report(self):
        if self.times:
            ms = 1000 * sum(self.times) / len(self.times)
            self.get_logger().info(f"{len(self.times)} frames in 10s, {ms:.0f} ms per frame")
            self.times.clear()


def main(args=None):
    rclpy.init(args=args)
    node = PeopleDetector()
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
