"""Turn YOLO boxes into ROS messages. No YOLO import here, so it is easy to unit test."""
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose


def to_detection_array(header, boxes_xyxy, scores, label="person") -> Detection2DArray:
    """boxes_xyxy: [[x1, y1, x2, y2], ...] in pixels -> vision_msgs/Detection2DArray.

    vision_msgs uses a box CENTRE + size (like YOLO labels, but in pixels).
    """
    out = Detection2DArray()
    out.header = header                          # same timestamp + frame as the camera image
    for (x1, y1, x2, y2), score in zip(boxes_xyxy, scores):
        det = Detection2D()
        det.header = header
        det.bbox.center.position.x = (x1 + x2) / 2.0
        det.bbox.center.position.y = (y1 + y2) / 2.0
        det.bbox.size_x = float(x2 - x1)
        det.bbox.size_y = float(y2 - y1)
        hyp = ObjectHypothesisWithPose()
        hyp.hypothesis.class_id = label
        hyp.hypothesis.score = float(score)
        det.results.append(hyp)
        out.detections.append(det)
    return out
