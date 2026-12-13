"""Integration test: feed a real photo through the detector node and expect people back.

Uses the sample street photo that ships with ultralytics, so no download is needed
besides the YOLO11n weights (~5 MB, first run only).
"""
import time

import pytest
import rclpy
from rclpy.executors import SingleThreadedExecutor
from std_msgs.msg import Int32
from vision_msgs.msg import Detection2DArray

ultralytics = pytest.importorskip("ultralytics")


def test_detector_finds_people_in_photo():
    from ultralytics.utils import ASSETS

    from escort_perception.image_publisher import ImagePublisher
    from escort_perception.people_detector import PeopleDetector

    rclpy.init(args=["--ros-args", "-p", f"path:={ASSETS / 'bus.jpg'}", "-p", "rate_hz:=5.0"])
    try:
        cam, det = ImagePublisher(), PeopleDetector()
        probe = rclpy.create_node("probe")
        got, counts = [], []
        probe.create_subscription(Detection2DArray, "people", got.append, 10)
        probe.create_subscription(Int32, "people_count", lambda m: counts.append(m.data), 10)
        ex = SingleThreadedExecutor()
        for n in (cam, det, probe):
            ex.add_node(n)
        end = time.time() + 60
        while not (got and counts) and time.time() < end:
            ex.spin_once(timeout_sec=0.1)
        assert got, "no detections received"
        assert counts[0] == len(got[0].detections) >= 3       # 4 people in the photo; 3 found at conf 0.4, 416 px
        assert all(d.results[0].hypothesis.class_id == "person" for d in got[0].detections)
    finally:
        rclpy.shutdown()
