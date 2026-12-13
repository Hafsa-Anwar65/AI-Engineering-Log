from std_msgs.msg import Header

from escort_perception.detections import to_detection_array


def test_boxes_become_centre_and_size():
    header = Header(frame_id="camera_optical_link")
    arr = to_detection_array(header, [[100, 50, 160, 250], [0, 0, 10, 20]], [0.9, 0.5])
    assert arr.header.frame_id == "camera_optical_link" and len(arr.detections) == 2
    d = arr.detections[0]
    assert (d.bbox.center.position.x, d.bbox.center.position.y) == (130.0, 150.0)
    assert (d.bbox.size_x, d.bbox.size_y) == (60.0, 200.0)
    assert d.results[0].hypothesis.class_id == "person"
    assert abs(d.results[0].hypothesis.score - 0.9) < 1e-6


def test_no_people_gives_empty_array():
    assert to_detection_array(Header(), [], []).detections == []
